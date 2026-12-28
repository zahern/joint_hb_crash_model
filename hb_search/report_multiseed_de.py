"""Multi-seed reporting for the CURRENT de_feature_search API.

Run from repository root:
 python -m hb_search.report_multiseed_de --data data_bundle/near_miss_hb_ecf_year.csv --out-dir runs/de_multiseed --seeds 42,43,44,45,46

Uses production de_feature_search and fit_nb_model. DE history returned by the
current API is per-generation incumbent, NOT unique evaluated specifications.
No zero-inflated models are requested. This is in-sample search stability only,
not an out-of-sample crash-proxy test or an RP search stability test.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from importlib.metadata import version

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from . import cohorts
from .hb_vs_crash_prediction_search import de_feature_search


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def run(data, out_dir, seeds, maxiter=60, popsize=15, threshold=.05, penalty=10.0):
    source = Path(data).resolve()
    out = Path(out_dir).resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('Output directory must be empty; use a new run directory')
    df, features = cohorts.load_segment_table(str(source))
    # Preserve original covariate scales; fit_nb_model handles scaling itself.
    out.mkdir(parents=True, exist_ok=True)
    trace, summary, selected = [], [], []
    for response, y in [('HB', 'nm_total'), ('CRASH', 'ObsCrashes')]:
        for seed in seeds:
            record = {'response': response, 'seed': seed, 'status': 'FAILED'}
            try:
                fit, chosen, history = de_feature_search(
                    df, features, y, 'log_len', label=f'{response}-{seed}',
                    maxiter=maxiter, popsize=popsize, seed=seed,
                    p_threshold=threshold, penalty=penalty)
                coefs = fit['coef_table']
                pmap = dict(zip(coefs['Variable'], coefs['p']))
                insignificant = [f for f in chosen if not np.isfinite(pmap.get(f, np.nan))
                                 or pmap[f] > threshold]
                valid = bool(fit['converged'] and np.isfinite(fit['bic'])
                             and not insignificant)
                record.update(status='OK' if valid else 'INADMISSIBLE',
                              bic=float(fit['bic']), n=int(fit['n']),
                              penalised_bic=float(fit['bic'] + penalty * len(insignificant)),
                              n_features=len(chosen), n_insignificant=len(insignificant),
                              converged=bool(fit['converged']),
                              selected=';'.join(chosen))
                for generation, value in enumerate(history):
                    trace.append({'response': response, 'seed': seed,
                                  'generation': generation,
                                  'best_penalised_bic': float(value)})
                for term in chosen:
                    selected.append({'response': response, 'seed': seed,
                                     'feature': term, 'p': float(pmap.get(term, np.nan))})
            except Exception as exc:
                record['error'] = repr(exc)
            summary.append(record)
            pd.DataFrame(summary).to_csv(out / 'seed_summary.csv', index=False)
            if trace:
                pd.DataFrame(trace).to_csv(out / 'generation_trace.csv', index=False)
    summ = pd.DataFrame(summary)
    if selected:
        pd.DataFrame(selected).to_csv(out / 'selected_terms.csv', index=False)
    for response in ['HB', 'CRASH']:
        sub = pd.DataFrame(trace)
        if sub.empty:
            continue
        sub = sub[sub.response == response]
        if sub.empty:
            continue
        fig, ax = plt.subplots()
        for seed, g in sub.groupby('seed'):
            ax.plot(g.generation, g.best_penalised_bic, label=str(seed))
        ax.set(xlabel='DE generation (not unique evaluations)',
               ylabel='Best penalised BIC', title=f'{response} search convergence')
        ax.legend(title='Seed')
        fig.tight_layout()
        fig.savefig(out / f'{response.lower()}_convergence.png', dpi=200)
        plt.close(fig)
    (out / 'manifest.json').write_text(json.dumps({
        'input': str(source), 'input_sha256': digest(source),
        'search_code_sha256': digest(Path(__file__).with_name('hb_vs_crash_prediction_search.py')),
        'report_code_sha256': digest(__file__), 'mcr_version': version('metacountregressor'),
        'seeds': seeds, 'maxiter': maxiter, 'popsize': popsize,
        'p_threshold': threshold, 'penalty': penalty,
        'interpretation': 'In-sample DE stability, not unique-evaluation or held-out validation',
        'failed_runs': int((summ.status == 'FAILED').sum()),
        'inadmissible_runs': int((summ.status == 'INADMISSIBLE').sum())
    }, indent=2, sort_keys=True), encoding='utf-8')
    return summ


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--seeds', default='42,43,44,45,46')
    p.add_argument('--maxiter', type=int, default=60)
    p.add_argument('--popsize', type=int, default=15)
    p.add_argument('--p-threshold', type=float, default=.05)
    p.add_argument('--penalty', type=float, default=10.)
    a = p.parse_args()
    seeds = [int(s) for s in a.seeds.split(',')]
    if not seeds or len(set(seeds)) != len(seeds) or a.maxiter < 1 or a.popsize < 2:
        p.error('Unique seeds, positive maxiter and popsize >= 2 are required')
    print(run(a.data, a.out_dir, seeds, a.maxiter, a.popsize,
              a.p_threshold, a.penalty).to_string(index=False))

if __name__ == '__main__':
    main()
