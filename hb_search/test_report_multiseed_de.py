"""Failure-path and coverage tests for the multi-seed report.

Run: python -m pytest hb_search/test_report_multiseed_de.py
"""
import json

import pandas as pd
import pytest

from hb_search import report_multiseed_de as rmd
from hb_search import threshold_search as ts


def make_csv(tmp_path):
    """Six rows: four covered (LGA label) and two uncovered."""
    df = pd.DataFrame({
        'segment_id': [f's{i}' for i in range(6)],
        'lga': ['A', 'A', 'B', 'B', None, '  '],
        'AADT': [1000.0, 2000.0, 1500.0, 2500.0, 3000.0, 3500.0],
        'SL': [60.0, 80.0, 70.0, 90.0, 100.0, 110.0],
        'segment_length_m': [100.0, 200.0, 300.0, 400.0, 500.0, 600.0],
        'HB_Total': [5.0, 0.0, 3.0, 1.0, 0.0, 0.0],
        'ObsCrashes': [1.0, 2.0, 0.0, 3.0, 4.0, 0.0],
    })
    path = tmp_path / 'cohort.csv'
    df.to_csv(path, index=False)
    return path


def stub_jobs(monkeypatch, behavior=None, calls=None):
    """Replace the engine, Git and threshold_search worker with fast fakes."""
    monkeypatch.setattr(rmd, '_engine', lambda: {
        'mcr_source': 'wheel', 'mcr_version': '0.0-test'})
    monkeypatch.setattr(rmd, '_git_head', lambda: 'testcommit')
    monkeypatch.setattr(rmd, '_term_pvalues', lambda df, part: {
        f: 0.01 for f in part['features']})

    def run_seed(job):
        df, candidates, response, seed, maxiter, popsize = job
        if calls is not None:
            calls.append({'response': response, 'seed': seed, 'rows': len(df),
                          'candidates': list(candidates), 'maxiter': maxiter,
                          'popsize': popsize})
        outcome = behavior(response, seed) if behavior else 'ACCEPT'
        if isinstance(outcome, Exception):
            raise outcome
        return {'response': response, 'seed': seed, 'features': ['AADT'],
                'penalised_bic': 10.0, 'bic': 10.0, 'll': -5.0, 'alpha': 1.0,
                'length_elasticity': 0.5, 'insignificant': 0,
                'converged': True, 'models_fitted': 7,
                'generations_since_improvement': 2,
                'trace': [12.0, 11.0, 10.0], 'metacount_ll': -5.0,
                'll_gap': 0.0, 'status': outcome}

    monkeypatch.setattr(rmd, '_run_seed', run_seed)


def test_covered_rows_production_settings_and_manifest(tmp_path, monkeypatch):
    csv = make_csv(tmp_path)
    calls = []
    stub_jobs(monkeypatch, calls=calls)
    out = tmp_path / 'run'
    receipts = out / 'receipts' / 'job1'
    receipts.mkdir(parents=True)
    start = {'status': 'PASS_VERSION_AND_WHEEL',
             'installed_version': '0.0-test', 'wheel_sha256': 'abc123'}
    (receipts / 'start.json').write_text(json.dumps(start), encoding='utf-8')
    monkeypatch.setenv('MCR_START_RECEIPT', str(receipts / 'start.json'))
    monkeypatch.setenv('MCR_EXPECTED_VERSION', '0.0-test')
    monkeypatch.setenv('MCR_EXPECTED_SHA256', 'abc123')
    rc = rmd.main(['--data', str(csv), '--out-dir', str(out), '--seeds', '42',
                   '--maxiter', '2', '--popsize', '3', '--workers', '1'])
    assert rc == 0
    assert len(calls) == 2
    assert all(c['rows'] == 4 for c in calls)
    assert {c['response'] for c in calls} == {'HB_Total', 'ObsCrashes'}
    assert all(c['maxiter'] == 2 and c['popsize'] == 3 for c in calls)

    manifest = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['p_threshold'] == pytest.approx(0.10)
    assert manifest['penalty'] == pytest.approx(10.0)
    assert manifest['rows'] == 4
    assert manifest['cohort']['rows_total'] == 6
    assert manifest['cohort']['rows_covered'] == 4
    assert manifest['cohort']['rows_excluded_uncovered'] == 2
    assert manifest['cohort']['fit_rows_per_model'] == 4
    assert manifest['cohort']['uncovered_coded_as_zero'] is False
    assert manifest['data_sha256'] == rmd.file_sha256(csv)
    assert manifest['mcr_source'] == 'wheel'
    assert manifest['mcr_version'] == '0.0-test'
    assert manifest['mcr_start_receipt']['wheel_sha256'] == 'abc123'
    assert manifest['git_head'] == 'testcommit'
    assert 'hb_search/report_multiseed_de.py' in manifest['code']
    assert manifest['accepted_runs'] == 2
    assert manifest['failed_runs'] == 0
    assert set(manifest['outputs_sha256']) >= {
        'seed_summary.csv', 'generation_trace.csv', 'selected_terms.csv',
        'hb_convergence.png', 'crash_convergence.png'}
    summary = pd.read_csv(out / 'seed_summary.csv')
    assert set(summary['status']) == {'ACCEPT'}
    assert set(summary['rows']) == {4}
    assert (out / 'parts' / 'HB_Total_seed42.json').is_file()
    assert (out / 'parts' / 'ObsCrashes_seed42.json').is_file()


def test_failed_seed_is_recorded_and_resume_skips_done_parts(
        tmp_path, monkeypatch):
    csv = make_csv(tmp_path)
    calls = []

    def behavior(response, seed):
        if response == 'HB_Total' and seed == 43:
            return RuntimeError('boom')
        if response == 'ObsCrashes' and seed == 43:
            return 'REJECT'
        return 'ACCEPT'

    stub_jobs(monkeypatch, behavior=behavior, calls=calls)
    out = tmp_path / 'run'
    args = ['--data', str(csv), '--out-dir', str(out), '--seeds', '42,43',
            '--maxiter', '2', '--popsize', '3', '--workers', '1']
    assert rmd.main(args) == 1
    summary = pd.read_csv(out / 'seed_summary.csv').set_index(
        ['response', 'seed'])
    assert summary.loc[('HB_Total', 43), 'status'] == 'FAILED'
    assert 'boom' in summary.loc[('HB_Total', 43), 'error']
    assert summary.loc[('ObsCrashes', 43), 'status'] == 'REJECT'
    assert summary.loc[('HB_Total', 42), 'status'] == 'ACCEPT'
    manifest = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['failed_runs'] == 1
    assert manifest['rejected_runs'] == 1
    assert manifest['accepted_runs'] == 2
    assert not (out / 'parts' / 'HB_Total_seed43.json').exists()
    assert (out / 'parts' / 'ObsCrashes_seed43.json').exists()

    calls.clear()
    stub_jobs(monkeypatch, behavior=lambda response, seed: 'ACCEPT',
              calls=calls)
    # The saved REJECT is kept, so the exit status stays nonzero.
    assert rmd.main(args) == 1
    assert [(c['response'], c['seed']) for c in calls] == [('HB_Total', 43)]
    summary = pd.read_csv(out / 'seed_summary.csv').set_index(
        ['response', 'seed'])
    assert summary.loc[('HB_Total', 43), 'status'] == 'ACCEPT'
    assert summary.loc[('ObsCrashes', 43), 'status'] == 'REJECT'
    manifest = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['failed_runs'] == 0
    assert manifest['rejected_runs'] == 1
    assert manifest['accepted_runs'] == 3
    assert (out / 'parts' / 'HB_Total_seed43.json').exists()


def test_output_dir_and_cli_guards_fail_closed(tmp_path, monkeypatch):
    csv = make_csv(tmp_path)
    stub_jobs(monkeypatch)
    dirty = tmp_path / 'dirty'
    dirty.mkdir()
    (dirty / 'notes.txt').write_text('x', encoding='utf-8')
    with pytest.raises(ValueError, match='unexpected files'):
        rmd.run(csv, dirty, [42], maxiter=2, popsize=3, workers=1)

    changed = tmp_path / 'changed'
    (changed / 'parts').mkdir(parents=True)
    ts.save_part(changed / 'parts', {'response': 'ObsCrashes', 'seed': 42,
                                     'features': ['AADT'],
                                     'status': 'ACCEPT'}, 'old-settings')
    with pytest.raises(ValueError, match='different settings'):
        rmd.run(csv, changed, [42], maxiter=2, popsize=3, workers=1)

    base = ['--data', str(csv), '--out-dir', str(tmp_path / 'cli'),
            '--workers', '1']
    with pytest.raises(SystemExit):
        rmd.main(base + ['--seeds', '1,1'])
    with pytest.raises(SystemExit):
        rmd.main(base + ['--maxiter', '0'])
    with pytest.raises(SystemExit):
        rmd.main(base + ['--popsize', '1'])
    with pytest.raises(SystemExit):
        rmd.main(base + ['--responses', 'NOPE'])


def test_bad_wheel_receipt_and_empty_cohort_fail(tmp_path, monkeypatch):
    csv = make_csv(tmp_path)
    stub_jobs(monkeypatch)
    receipt = tmp_path / 'start.json'
    receipt.write_text(json.dumps({
        'status': 'PASS_VERSION_AND_WHEEL', 'installed_version': '0.0-test',
        'wheel_sha256': 'other'}), encoding='utf-8')
    monkeypatch.setenv('MCR_START_RECEIPT', str(receipt))
    monkeypatch.setenv('MCR_EXPECTED_VERSION', '0.0-test')
    monkeypatch.setenv('MCR_EXPECTED_SHA256', 'expected')
    with pytest.raises(ValueError, match='sha256'):
        rmd.run(csv, tmp_path / 'bad_receipt', [42], maxiter=2, popsize=3,
                workers=1)

    receipt.write_text(json.dumps({
        'status': 'PASS_VERSION_AND_WHEEL', 'installed_version': '0.0-test',
        'wheel_sha256': 'expected'}), encoding='utf-8')
    monkeypatch.setattr(rmd, '_engine', lambda: {
        'mcr_source': 'checkout abc', 'mcr_version': '0.0-test'})
    with pytest.raises(ValueError, match='wheel'):
        rmd.run(csv, tmp_path / 'checkout', [42], maxiter=2, popsize=3,
                workers=1)

    monkeypatch.delenv('MCR_START_RECEIPT')
    raw = pd.read_csv(csv)
    raw['lga'] = None
    raw['HB_Total'] = 0.0
    uncovered = tmp_path / 'uncovered.csv'
    raw.to_csv(uncovered, index=False)
    with pytest.raises(ValueError, match='no covered segments'):
        rmd.run(uncovered, tmp_path / 'uncovered_out', [42], maxiter=2,
                popsize=3, workers=1)


def test_shared_hash_helper_and_settings_id(tmp_path):
    path = tmp_path / 'bytes.bin'
    path.write_bytes(b'abc')
    assert rmd.file_sha256 is ts.file_sha256
    assert rmd.file_sha256(path) == (
        'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad')
    config = ts.make_config('datahash', 4, ['AADT'], 2, 3,
                            {'mcr_source': 'wheel', 'mcr_version': '0.0-test'})
    assert config['p_threshold'] == pytest.approx(0.10)
    assert config['penalty'] == pytest.approx(10.0)
    assert ts.settings_id(config) == ts.settings_id(
        dict(reversed(list(config.items()))))
