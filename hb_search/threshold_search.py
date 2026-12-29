#!/usr/bin/env python3
"""Search the hard-braking model at different braking thresholds.

The published searches use the total hard-braking count, 99.6% of which is the
loosest (Candidate) tier. This one repeats the feature search for the total,
the Critical-Likely count and the crash count under identical conditions:

* covered segments only, so an unknown count is never coded as zero;
* the segment-length coefficient is estimated: length is in every model and
  carries no penalty;
* the published objective and solver: BIC plus a penalty per covariate with
  p > 0.10, scipy differential evolution over inclusion masks;
* several independent seeds, because one plateau does not show a global optimum.

The published code needs seconds per candidate model, so candidates are scored
by a Newton NB2 fit. Every winner is refitted with
hb_vs_crash_prediction_search.fit_nb_model (metacountregressor) and marked
REJECT if the two log-likelihoods differ or the refit does not converge.

Features are selected on all covered segments: the results compare
specifications and are not held-out evidence. Random-parameter roles are not
searched. Finished searches are saved one by one, and rerunning with the same
--out and settings resumes.

Usage:
  python -m hb_search.threshold_search --out runs/threshold_search --workers 8
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from itertools import combinations_with_replacement
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution
from scipy.special import digamma, gammaln, polygamma
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
LENGTH = 'log_len'
RESPONSES = ('HB_Total', 'hb_critical', 'ObsCrashes')
P_THRESHOLD, PENALTY = 0.10, 10.0
LL_TOLERANCE = 0.5


def file_sha256(path):
    """SHA-256 of a file, read in 1 MiB blocks."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def covered(df):
    """An LGA label or a matched event (prepare_proxy_validation_input)."""
    lga = df['lga']
    labelled = lga.notna() & (lga.astype(str).str.strip() != '')
    return labelled | (df['HB_Total'].fillna(0) > 0)


def _loglik(y, eta, a):
    """NB2 log-likelihood by row; a = log(alpha)."""
    r = np.exp(-a)
    log_r_mu = np.logaddexp(-a, eta)
    return (gammaln(y + r) - gammaln(r) - gammaln(y + 1)
            - r * (a + log_r_mu) + y * (eta - log_r_mu))


def _derivatives(d, y, eta, a):
    """Gradient and Hessian for (beta, log alpha)."""
    r, mu = np.exp(-a), np.exp(eta)
    s = r + mu
    g_eta = r * (y - mu) / s
    h_eta = -r * mu * (r + y) / s ** 2
    dr = (digamma(y + r) - digamma(r) + np.log(r / s) + 1 - (r + y) / s)
    drr = (polygamma(1, y + r) - polygamma(1, r) + 1 / r - 2 / s
           + (r + y) / s ** 2)
    cross = -r * mu * (y - mu) / s ** 2
    k = d.shape[1]
    grad = np.append(d.T @ g_eta, -r * dr.sum())
    hess = np.empty((k + 1, k + 1))
    hess[:k, :k] = d.T @ (d * h_eta[:, None])
    hess[:k, k] = hess[k, :k] = d.T @ cross
    hess[k, k] = r * dr.sum() + r * r * drr.sum()
    return grad, hess


def fit_nb2(x, y, maxiter=100, tol=1e-6):
    """NB2 maximum likelihood on standardised columns of x."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    sd = x.std(0)
    d = np.column_stack([np.ones(len(y)),
                         (x - x.mean(0)) / np.where(sd > 0, sd, 1.0)])
    k = d.shape[1]
    theta = np.zeros(k + 1)
    theta[0] = np.log(max(y.mean(), 0.01))
    eta = d @ theta[:-1]
    ll, converged = _loglik(y, eta, 0.0).sum(), False
    hess = None
    for _ in range(maxiter):
        grad, hess = _derivatives(d, y, eta, theta[-1])
        # Ascent direction even where the Hessian is not negative definite.
        w, v = np.linalg.eigh(-hess)
        step = v @ ((v.T @ grad) / np.maximum(np.abs(w), 1e-6 * abs(w).max()))
        if grad @ step < tol:
            converged = bool(w.min() > 1e-8 * w.max())
            break
        step *= min(1.0, 5.0 / np.abs(step).max())
        size = 1.0
        while size > 1e-8:
            new = theta + size * step
            new_eta = np.clip(d @ new[:-1], -30, 30)
            new_ll = _loglik(y, new_eta, new[-1]).sum()
            if np.isfinite(new_ll) and new_ll > ll:
                theta, eta, ll = new, new_eta, new_ll
                break
            size /= 2
        else:
            break
    p = np.full(k - 1, np.nan)
    if converged:
        se = np.sqrt(np.diag(np.linalg.inv(-hess)))[1:k]
        p = 2 * norm.sf(np.abs(theta[1:k] / se))
    return {'ll': float(ll), 'k': k + 1, 'p': p, 'converged': converged,
            'alpha': float(np.exp(theta[-1])),
            'slopes': theta[1:k] / np.where(sd > 0, sd, 1.0),
            'bic': float((k + 1) * np.log(len(y)) - 2 * ll)}


def fit_spec(df, features, response):
    return fit_nb2(df[list(features) + [LENGTH]].to_numpy(),
                   df[response].to_numpy())


def search(df, candidates, response, seed, maxiter=80, popsize=20):
    """One differential-evolution search over covariate masks."""
    candidates = list(candidates)
    x = df[candidates + [LENGTH]].to_numpy(dtype=float)
    y = df[response].to_numpy(dtype=float)
    scores = {}

    def score(position):
        mask = np.asarray(position) > 0.5
        key = mask.tobytes()
        if key not in scores:
            fit = fit_nb2(x[:, np.append(mask, True)], y)
            weak = int((~(fit['p'][:-1] <= P_THRESHOLD)).sum())
            scores[key] = (fit['bic'] + PENALTY * weak if fit['converged']
                           else 1e12)
        return scores[key]

    trace = []
    result = differential_evolution(
        score, [(0.0, 1.0)] * len(candidates), maxiter=maxiter,
        popsize=popsize, seed=seed, mutation=(0.4, 1.4), recombination=0.7,
        tol=0.0, polish=False,
        callback=lambda xk, convergence=None: trace.append(score(xk)))
    chosen = [c for c, v in zip(candidates, result.x) if v > 0.5]
    fit = fit_spec(df, chosen, response)
    return {'response': response, 'seed': seed, 'features': chosen,
            'penalised_bic': float(result.fun), 'bic': fit['bic'],
            'll': fit['ll'], 'alpha': fit['alpha'],
            'length_elasticity': float(fit['slopes'][-1]),
            'insignificant': int((~(fit['p'][:-1] <= P_THRESHOLD)).sum()),
            'converged': fit['converged'], 'models_fitted': len(scores),
            'generations_since_improvement': _stalled(trace),
            'trace': [float(v) for v in trace]}


def _stalled(trace):
    return len(trace) - 1 - int(np.argmin(trace)) if trace else 0


def verify(df, part):
    """Refit the winner with metacountregressor and set its status."""
    sys.path.insert(0, str(ROOT / 'hb_search'))
    import hb_vs_crash_prediction_search as published
    frame = df.assign(_no_offset=0.0)
    ref = published.fit_nb_model(frame, part['features'] + [LENGTH],
                                 part['response'], '_no_offset')
    gap = float(ref['ll'] - part['ll'])
    ok = bool(part['converged'] and ref['converged']
              and abs(gap) <= LL_TOLERANCE)
    return {**part, 'metacount_ll': float(ref['ll']), 'll_gap': gap,
            'status': 'ACCEPT' if ok else 'REJECT'}


def best(parts, response):
    ok = [p for p in parts
          if p['response'] == response and p['status'] == 'ACCEPT']
    return min(ok, key=lambda p: p['penalised_bic']) if ok else None


def _jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 1.0


def summarise(df, parts):
    """Selection frequency, overlap and specification transfer."""
    ok = [p for p in parts if p['status'] == 'ACCEPT']
    names = list(dict.fromkeys(p['response'] for p in ok))
    freq, overlap, transfer = [], [], []
    for name in names:
        runs = [p['features'] for p in ok if p['response'] == name]
        for f in dict.fromkeys(f for run in runs for f in run):
            freq.append({'response': name, 'feature': f, 'seeds': len(runs),
                         'share': sum(f in run for run in runs) / len(runs)})
    for a, b in combinations_with_replacement(names, 2):
        pairs = [_jaccard(p['features'], q['features'])
                 for i, p in enumerate(ok) for j, q in enumerate(ok)
                 if p['response'] == a and q['response'] == b
                 and (a != b or i < j)]
        overlap.append({
            'response_a': a, 'response_b': b,
            'best_spec_jaccard': _jaccard(best(ok, a)['features'],
                                          best(ok, b)['features']),
            'mean_jaccard_across_seeds': (float(np.mean(pairs)) if pairs
                                          else np.nan)})
    for target in names:
        native = fit_spec(df, best(ok, target)['features'], target)['bic']
        for source in names:
            fit = fit_spec(df, best(ok, source)['features'], target)
            transfer.append({'specification': source, 'fitted_to': target,
                             'bic': fit['bic'], 'delta_bic':
                             fit['bic'] - native,
                             'converged': fit['converged']})
    return pd.DataFrame(freq), pd.DataFrame(overlap), pd.DataFrame(transfer)


def make_config(data_sha256, rows, candidates, maxiter, popsize, engine):
    """Settings record shared with reports; hash it with settings_id."""
    return {'data_sha256': data_sha256, 'rows': int(rows),
            'candidates': list(candidates), 'maxiter': int(maxiter),
            'popsize': int(popsize), 'p_threshold': P_THRESHOLD,
            'penalty': PENALTY, **engine}


def settings_id(config):
    return hashlib.sha256(
        json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]


def _part_path(folder, response, seed):
    return Path(folder) / f'{response}_seed{seed}.json'


def save_part(folder, part, settings):
    path = _part_path(folder, part['response'], part['seed'])
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps({**part, 'settings': settings}, indent=1),
                   encoding='utf-8')
    tmp.replace(path)


def load_part(folder, response, seed, settings):
    path = _part_path(folder, response, seed)
    if not path.is_file():
        return None
    part = json.loads(path.read_text(encoding='utf-8'))
    if part['settings'] != settings:
        raise ValueError(f'{path} was made with different settings; '
                         'use a new --out')
    return part


def _run(job):
    df, candidates, response, seed, maxiter, popsize = job
    return verify(df, search(df, candidates, response, seed, maxiter, popsize))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--data', default=str(ROOT / 'near_miss_hb_ecf_year.csv'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--responses', nargs='+', default=list(RESPONSES))
    ap.add_argument('--seeds', type=int, nargs='+',
                    default=[42, 43, 44, 45, 46])
    ap.add_argument('--maxiter', type=int, default=80)
    ap.add_argument('--popsize', type=int, default=20)
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args(argv)
    # One thread per worker: the processes already use the cores.
    for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[var] = '1'
    import mcr_provenance
    from . import cohorts
    df, candidates = cohorts.load_segment_table(args.data)
    df = df[covered(df)].reset_index(drop=True)
    candidates = [c for c in candidates if df[c].std() > 1e-10]
    config = make_config(file_sha256(args.data), len(df), candidates,
                         args.maxiter, args.popsize, mcr_provenance.engine())
    settings = settings_id(config)
    out = Path(args.out)
    (out / 'parts').mkdir(parents=True, exist_ok=True)
    parts, jobs = [], []
    for response in args.responses:
        for seed in args.seeds:
            done = load_part(out / 'parts', response, seed, settings)
            if done:
                parts.append(done)
            else:
                jobs.append((df, candidates, response, seed, args.maxiter,
                             args.popsize))
    print(f'{len(df):,} covered segments, {len(candidates)} candidates, '
          f'{len(parts)} searches already done, {len(jobs)} to run', flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(_run, j) for j in jobs]):
            part = future.result()
            save_part(out / 'parts', part, settings)
            parts.append(part)
            print(f"{part['response']} seed {part['seed']}: {part['status']} "
                  f"penalised BIC {part['penalised_bic']:.1f}, "
                  f"{len(part['features'])} covariates, "
                  f"{part['models_fitted']} models", flush=True)
    order = {r: i for i, r in enumerate(args.responses)}
    parts.sort(key=lambda p: (order[p['response']], p['seed']))
    table = pd.DataFrame(parts).drop(columns=['trace', 'settings'],
                                     errors='ignore')
    table['features'] = table['features'].map(' '.join)
    table.to_csv(out / 'searches.csv', index=False)
    (out / 'manifest.json').write_text(json.dumps(
        {**config, 'data': Path(args.data).name, 'responses': args.responses,
         'seeds': args.seeds, 'length': 'estimated, in every model'},
        indent=2), encoding='utf-8')
    missing = [r for r in args.responses if best(parts, r) is None]
    if missing:
        print(f'no accepted search for {missing}')
        return 1
    for name, frame in zip(('selection_frequency', 'overlap', 'spec_transfer'),
                           summarise(df, parts)):
        frame.to_csv(out / f'{name}.csv', index=False)
        print(f'\n{name}\n{frame.to_string(index=False)}')
    return 0 if all(p['status'] == 'ACCEPT' for p in parts) else 1


if __name__ == '__main__':
    raise SystemExit(main())
