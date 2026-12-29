#!/usr/bin/env python3
"""Multi-seed convergence report for the hard-braking and crash searches.

Reuses hb_search.threshold_search: the same covered cohort (an LGA label or a
matched event, never unknown-as-zero), the published objective and solver
(BIC plus 10 per covariate with p > 0.10, scipy differential evolution over
inclusion masks), the fast NB2 screening fit with a unique-mask cache, and the
metacountregressor refit of every winner (threshold_search.verify, ACCEPT only
when both fits converge and their log-likelihoods agree). Segment length is an
estimated covariate in every model.

Outputs per seed: status, coefficients, penalised BIC, selected terms, DE best
trace by generation; plots compare seeds. Finished seeds are saved under
parts/ and resumed with the same --out-dir and settings. This is in-sample
search stability only, not held-out validation or a random-parameter search.

Usage:
  python -m hb_search.report_multiseed_de --data data_bundle/near_miss_hb_ecf_year.csv \
      --out-dir runs/de_multiseed --seeds 42,43,44,45,46 --workers 4
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import cohorts
from . import threshold_search as ts

ROOT = Path(__file__).resolve().parents[1]
RESPONSES = ('HB_Total', 'ObsCrashes')
PLOTS = {'HB_Total': 'hb_convergence.png', 'ObsCrashes': 'crash_convergence.png'}
OUTPUT_FILES = ('seed_summary.csv', 'generation_trace.csv', 'selected_terms.csv')
SUMMARY_COLUMNS = [
    'response', 'seed', 'status', 'rows', 'features', 'n_features', 'bic',
    'penalised_bic', 'll', 'alpha', 'length_elasticity', 'insignificant',
    'converged', 'models_fitted', 'generations_since_improvement',
    'metacount_ll', 'll_gap', 'error',
]
PART_FIELDS = ('status', 'bic', 'penalised_bic', 'll', 'alpha',
               'length_elasticity', 'insignificant', 'converged',
               'models_fitted', 'generations_since_improvement',
               'metacount_ll', 'll_gap')
CODE_FILES = (
    'hb_search/report_multiseed_de.py',
    'hb_search/threshold_search.py',
    'hb_search/hb_vs_crash_prediction_search.py',
    'hb_search/cohorts.py',
    'mcr_provenance.py',
    'scripts/verify_mcr_release.py',
)


def _plot_name(response):
    return PLOTS.get(response, f'{response}_convergence.png')


# One file-hash implementation, shared with threshold_search.main.
file_sha256 = ts.file_sha256


def _engine():
    """Source and version of the metacountregressor this interpreter imports."""
    import mcr_provenance
    return mcr_provenance.engine()


def _start_receipt(engine):
    """Load and cross-check the wheel receipt written at PBS job start."""
    path = os.environ.get('MCR_START_RECEIPT', '')
    if not path:
        return None
    rec = json.loads(Path(path).read_text(encoding='utf-8'))
    if not str(rec.get('status', '')).startswith('PASS'):
        raise ValueError(f'MCR start receipt is not PASS: {path}')
    version = os.environ.get('MCR_EXPECTED_VERSION')
    if version and rec.get('installed_version') != version:
        raise ValueError(
            f"MCR start receipt version {rec.get('installed_version')} "
            f'!= {version}')
    sha = os.environ.get('MCR_EXPECTED_SHA256')
    if sha and str(rec.get('wheel_sha256', '')).lower() != sha.lower():
        raise ValueError('MCR start receipt wheel sha256 does not match '
                         'MCR_EXPECTED_SHA256')
    if engine.get('mcr_source') != 'wheel':
        raise ValueError(
            f"mcr_source is {engine.get('mcr_source')!r}, not the installed "
            'wheel; the start receipt cannot verify a source checkout')
    if rec.get('installed_version') != engine.get('mcr_version'):
        raise ValueError(
            f"mcr_provenance reports {engine.get('mcr_version')} but the start "
            f"receipt records {rec.get('installed_version')}")
    return rec


def _git_head():
    """Best-effort HEAD commit for the manifest; None outside git."""
    try:
        proc = subprocess.run(
            ['git', '-c', 'safe.directory=*', 'rev-parse', 'HEAD'],
            cwd=str(ROOT), capture_output=True, text=True, timeout=15)
        return proc.stdout.strip() if proc.returncode == 0 else None
    except Exception:
        return None


def _code_hashes():
    missing = [name for name in CODE_FILES if not (ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError(f'missing code files for manifest: {missing}')
    return {name: file_sha256(ROOT / name) for name in CODE_FILES}


def _versions():
    import scipy
    return {
        'python': platform.python_version(),
        'numpy': np.__version__,
        'pandas': pd.__version__,
        'scipy': scipy.__version__,
        'matplotlib': matplotlib.__version__,
    }


def _run_seed(job):
    """Reuse the threshold_search worker (search plus metacountregressor verify)."""
    return ts._run(job)


def _term_pvalues(df, part):
    """Exploratory fast-NB2 p-values for one winner's selected terms."""
    fit = ts.fit_spec(df, part['features'], part['response'])
    p = fit['p']
    return {f: float(p[i]) for i, f in enumerate(part['features'])
            if i < len(p)}


def _summary_row(response, seed, rows, part=None, error=None):
    row = {c: np.nan for c in SUMMARY_COLUMNS}
    row.update(response=response, seed=seed, rows=rows)
    if part is None:
        row.update(status='FAILED', features='', error=str(error))
        return row
    features = list(part.get('features') or [])
    row.update(status=part.get('status', 'REJECT'),
               features=' '.join(features), n_features=len(features),
               error='')
    for key in PART_FIELDS:
        if key != 'status' and key in part:
            row[key] = part[key]
    return row


def _trace_frame(parts):
    rows = []
    for part in parts:
        for generation, value in enumerate(part.get('trace') or []):
            rows.append({'response': part['response'], 'seed': part['seed'],
                         'generation': generation,
                         'best_penalised_bic': float(value)})
    return pd.DataFrame(rows, columns=[
        'response', 'seed', 'generation', 'best_penalised_bic'])


def _selected_frame(df, parts):
    rows = []
    for part in parts:
        if part.get('status') not in ('ACCEPT', 'REJECT'):
            continue
        pvals = _term_pvalues(df, part)
        for term in part.get('features') or []:
            rows.append({
                'response': part['response'], 'seed': part['seed'],
                'status': part.get('status'), 'feature': term,
                'p': float(pvals.get(term, np.nan)),
            })
    return pd.DataFrame(rows, columns=[
        'response', 'seed', 'status', 'feature', 'p'])


def _write_plots(out, responses, trace):
    written = []
    for response in responses:
        sub = trace[trace['response'] == response]
        if sub.empty:
            continue
        fig, ax = plt.subplots()
        for seed, group in sub.groupby('seed'):
            ax.plot(group['generation'], group['best_penalised_bic'],
                    label=str(seed))
        ax.set(xlabel='DE generation (best-so-far, not unique evaluations)',
               ylabel='Penalised BIC',
               title=f'{response} search convergence')
        ax.legend(title='Seed')
        fig.tight_layout()
        path = out / _plot_name(response)
        fig.savefig(path, dpi=200)
        plt.close(fig)
        written.append(path)
    return written


def run(data, out_dir, seeds, maxiter=80, popsize=20, workers=4,
        responses=RESPONSES):
    """Run or resume the multi-seed report; return the seed summary frame."""
    seeds = list(seeds)
    responses = list(dict.fromkeys(responses))
    unknown = [r for r in responses if r not in ts.RESPONSES]
    if unknown:
        raise ValueError(f'unknown responses {unknown}; choose from '
                         f'{list(ts.RESPONSES)}')
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('seeds must be non-empty and unique')
    if maxiter < 1 or popsize < 2 or workers < 1:
        raise ValueError('maxiter >= 1, popsize >= 2 and workers >= 1 required')

    source = Path(data).resolve()
    if not source.is_file():
        raise FileNotFoundError(f'data file not found: {source}')
    out = Path(out_dir).resolve()
    allowed = {'parts', 'receipts', 'manifest.json', *OUTPUT_FILES,
               *(_plot_name(r) for r in ts.RESPONSES)}
    if out.exists() and not out.is_dir():
        raise ValueError(f'output path is not a directory: {out}')
    if out.is_dir():
        extra = sorted(p.name for p in out.iterdir() if p.name not in allowed)
        if extra:
            raise ValueError(f'output directory has unexpected files {extra}; '
                             'use a new run directory')

    engine = _engine()
    receipt = _start_receipt(engine)

    df_all, candidates = cohorts.load_segment_table(str(source))
    missing = [c for c in ('HB_Total', 'lga', ts.LENGTH, *responses)
               if c not in df_all.columns]
    if missing:
        raise ValueError(f'data is missing columns: {missing}')
    rows_total = int(len(df_all))
    covered = ts.covered(df_all)
    rows_covered = int(covered.sum())
    df = df_all.loc[covered].reset_index(drop=True)
    if df.empty:
        raise ValueError('no covered segments in the data')
    dropped = [c for c in candidates if df[c].std() <= 1e-10]
    candidates = [c for c in candidates if df[c].std() > 1e-10]
    if not candidates:
        raise ValueError('no candidate feature has spread on covered segments')
    needed = candidates + responses + [ts.LENGTH]
    missing_values = {c: int(df[c].isna().sum()) for c in needed
                      if df[c].isna().any()}
    if missing_values:
        raise ValueError('covered cohort has missing values in model columns: '
                         f'{missing_values}')

    out.mkdir(parents=True, exist_ok=True)
    (out / 'parts').mkdir(parents=True, exist_ok=True)
    data_sha = file_sha256(source)
    config = ts.make_config(data_sha, len(df), candidates, maxiter, popsize,
                            engine)
    settings = ts.settings_id(config)

    results, jobs = {}, []
    for response in responses:
        for seed in seeds:
            done = ts.load_part(out / 'parts', response, seed, settings)
            if done is not None:
                results[(response, seed)] = ('part', done)
            else:
                jobs.append((df, candidates, response, seed, maxiter, popsize))
    print(f'{len(df):,} covered segments of {rows_total:,}, '
          f'{len(candidates)} candidates, {len(results)} searches saved, '
          f'{len(jobs)} to run', flush=True)

    def _finish(job, part):
        response, seed = job[2], job[3]
        part = {**part, 'response': part.get('response', response),
                'seed': part.get('seed', seed)}
        ts.save_part(out / 'parts', part, settings)
        results[(response, seed)] = ('part', part)
        print(f"{response} seed {seed}: {part.get('status', 'REJECT')} "
              f"penalised BIC {part.get('penalised_bic', float('nan')):.1f}, "
              f"{len(part.get('features') or [])} covariates, "
              f"{part.get('models_fitted', 0)} models", flush=True)

    if jobs and workers <= 1:
        for job in jobs:
            try:
                part = _run_seed(job)
            except Exception as exc:
                results[(job[2], job[3])] = ('error', exc)
                print(f'{job[2]} seed {job[3]}: FAILED {exc!r}', flush=True)
            else:
                _finish(job, part)
    elif jobs:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            futures = {pool.submit(_run_seed, job): job for job in jobs}
            for future in as_completed(futures):
                job = futures[future]
                try:
                    part = future.result()
                except Exception as exc:
                    results[(job[2], job[3])] = ('error', exc)
                    print(f'{job[2]} seed {job[3]}: FAILED {exc!r}', flush=True)
                else:
                    _finish(job, part)

    summary_rows, parts = [], []
    for response in responses:
        for seed in seeds:
            kind, value = results.get(
                (response, seed), ('error', RuntimeError('search did not run')))
            if kind == 'part':
                parts.append(value)
                summary_rows.append(_summary_row(
                    response, seed, len(df), part=value))
            else:
                summary_rows.append(_summary_row(
                    response, seed, len(df), error=repr(value)))
    summary = pd.DataFrame(summary_rows, columns=SUMMARY_COLUMNS)
    trace = _trace_frame(parts)
    selected = _selected_frame(df, parts)
    summary.to_csv(out / 'seed_summary.csv', index=False)
    trace.to_csv(out / 'generation_trace.csv', index=False)
    selected.to_csv(out / 'selected_terms.csv', index=False)
    _write_plots(out, responses, trace)
    output_names = [*OUTPUT_FILES,
                    *(_plot_name(r) for r in responses
                      if (out / _plot_name(r)).is_file())]
    manifest = {
        'schema': 'hb_search.report_multiseed_de/1',
        'interpretation': (
            'In-sample multi-seed DE search stability on covered segments; '
            'not held-out validation, not unique-evaluation counts, and not '
            'a random-parameter search'),
        'data': str(source),
        'data_sha256': data_sha,
        'rows': len(df),
        'candidates': candidates,
        'cohort': {
            'definition': ('LGA label present or HB_Total > 0 '
                           '(threshold_search.covered); uncovered rows are '
                           'excluded, never coded as zero HB'),
            'rows_total': rows_total,
            'rows_covered': rows_covered,
            'rows_excluded_uncovered': rows_total - rows_covered,
            'rows_used': len(df),
            'fit_rows_per_model': len(df),
            'uncovered_coded_as_zero': False,
            'candidates_dropped_constant': dropped,
        },
        'responses': responses,
        'seeds': seeds,
        'maxiter': maxiter,
        'popsize': popsize,
        'p_threshold': ts.P_THRESHOLD,
        'penalty': ts.PENALTY,
        'length': 'log_len estimated in every model, no penalty',
        'offset': 'none; the feature search uses no exposure offset',
        'settings': settings,
        'mcr_source': engine.get('mcr_source'),
        'mcr_version': engine.get('mcr_version'),
        'mcr_start_receipt': receipt,
        'expected_mcr_version': os.environ.get('MCR_EXPECTED_VERSION') or None,
        'expected_mcr_sha256': os.environ.get('MCR_EXPECTED_SHA256') or None,
        'pbs_job': os.environ.get('PBS_JOBID') or None,
        'code': _code_hashes(),
        'git_head': _git_head(),
        'versions': _versions(),
        'runs': int(len(summary)),
        'accepted_runs': int((summary['status'] == 'ACCEPT').sum()),
        'rejected_runs': int((summary['status'] == 'REJECT').sum()),
        'failed_runs': int((summary['status'] == 'FAILED').sum()),
        'status_counts': {str(k): int(v) for k, v in
                          summary['status'].value_counts().items()},
        'outputs_sha256': {name: file_sha256(out / name)
                           for name in output_names},
    }
    (out / 'manifest.json').write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + '\n',
        encoding='utf-8')
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--data', required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--seeds', default='42,43,44,45,46')
    p.add_argument('--responses', nargs='+', default=list(RESPONSES))
    p.add_argument('--maxiter', type=int, default=80)
    p.add_argument('--popsize', type=int, default=20)
    p.add_argument('--workers', type=int, default=4)
    a = p.parse_args(argv)
    try:
        seeds = [int(s) for s in a.seeds.split(',')]
    except ValueError:
        p.error('seeds must be comma-separated integers')
    if not seeds or len(set(seeds)) != len(seeds):
        p.error('seeds must be non-empty and unique')
    if a.maxiter < 1 or a.popsize < 2 or a.workers < 1:
        p.error('maxiter >= 1, popsize >= 2 and workers >= 1 are required')
    bad = [r for r in a.responses if r not in ts.RESPONSES]
    if bad:
        p.error(f'unknown responses {bad}; choose from {list(ts.RESPONSES)}')
    summary = run(a.data, a.out_dir, seeds, maxiter=a.maxiter,
                  popsize=a.popsize, workers=a.workers,
                  responses=a.responses)
    print(summary.to_string(index=False))
    bad_runs = summary.empty or not (summary['status'] == 'ACCEPT').all()
    if bad_runs:
        not_accepted = int((summary['status'] != 'ACCEPT').sum())
        print(f'{not_accepted} of {len(summary)} seed searches are not ACCEPT; '
              f'see {a.out_dir}', file=sys.stderr)
    return 1 if bad_runs else 0


if __name__ == '__main__':
    raise SystemExit(main())
