"""The committed table must be what the committed run outputs produce."""
import pandas as pd
import pytest

from hb_search import write_increment_table as w


def test_region_interval_covers_zero_only_when_regions_disagree():
    n = [100] * 10
    agree = pd.DataFrame({'n': n, 'd': [0.9, 1.1] * 5})
    split = pd.DataFrame({'n': n, 'd': [-1.0, 1.2] * 5})
    low, high = w.region_interval(agree, 'd')
    assert 0.9 <= low < high <= 1.1
    low, high = w.region_interval(split, 'd')
    assert low < 0 < high


def test_table_matches_the_run_outputs():
    assert w.OUT.read_text(encoding='utf-8') == w.build(w.ROOT / 'runs')


def test_sign_flip_p_is_exact_over_regions():
    n = [100] * 10
    one_way = pd.DataFrame({'n': n, 'd': [1.0] * 10})
    split = pd.DataFrame({'n': n, 'd': [1.0, -1.0] * 5})
    assert w.sign_flip_p(one_way, 'd') == 2 / 2 ** 10
    assert w.sign_flip_p(split, 'd') == 1.0


def test_paired_difference_matches_regions_by_name():
    a = pd.DataFrame({'lga': ['x', 'y'], 'n': [1, 2], 'H1-G1': [3.0, 5.0]})
    b = pd.DataFrame({'lga': ['y', 'x'], 'n': [2, 1], 'H1-G1': [1.0, 1.0]})
    d = w.paired(a, b, 'H1-G1').set_index('lga')['H1-G1']
    assert d['x'] == 2.0 and d['y'] == 4.0


def test_threshold_table_matches_the_run_outputs():
    assert w.THRESHOLD_OUT.read_text(encoding='utf-8') == (
        w.build_threshold(w.ROOT / 'runs'))


def search_run(folder):
    """Three winners: crash {a,b}, total {a,c}, critical {a,b,c}."""
    (folder / 'threshold_search').mkdir(parents=True)
    rows = [('HB_Total', 'AADT NL', .8), ('hb_critical', 'AADT SL NL', .7),
            ('ObsCrashes', 'AADT SL', .5)]
    pd.DataFrame([
        {'response': r, 'seed': s, 'features': f, 'penalised_bic': 10.0,
         'length_elasticity': e, 'status': 'ACCEPT'}
        for r, f, e in rows for s in (1, 2)]).to_csv(
            folder / 'threshold_search' / 'searches.csv', index=False)
    names = [r for r, _, _ in rows]
    pd.DataFrame([
        {'specification': a, 'fitted_to': b, 'converged': True,
         'delta_bic': 0.0 if a == b else 10.0 * i + j}
        for i, a in enumerate(names, 1) for j, b in enumerate(names, 1)
    ]).to_csv(folder / 'threshold_search' / 'spec_transfer.csv', index=False)
    return folder


def row(text, start):
    line, = [x for x in text.splitlines() if x.startswith(start)]
    return [c.strip().rstrip('\\') for c in line.split('&')][1:]


def test_search_table_counts_shared_variables_and_directions(tmp_path):
    text = w.build_search(search_run(tmp_path))
    assert row(text, 'Speed Limit') == ['---', r'$\checkmark$',
                                        r'$\checkmark$']
    assert row(text, 'Shared with the crash model') == [
        '1 of 3 (0.33)', '2 of 3 (0.67)', '']
    # total is response 1, critical 2, crashes 3: spec 1 on crashes is 13.
    assert row(text, 'Its variables fitted to crashes') == [
        '$+13.0$', '$+23.0$', '']
    assert row(text, 'Crash variables fitted to it') == [
        '$+31.0$', '$+32.0$', '']
    assert row(text, 'Seeds finding this model') == ['2/2', '2/2', '2/2']


def test_search_table_refuses_a_rejected_winner(tmp_path):
    folder = search_run(tmp_path)
    path = folder / 'threshold_search' / 'searches.csv'
    table = pd.read_csv(path)
    table.loc[table.response == 'hb_critical', 'status'] = 'REJECT'
    table.to_csv(path, index=False)
    with pytest.raises(ValueError, match='hb_critical'):
        w.build_search(folder)


def test_search_table_matches_the_run_outputs():
    assert w.SEARCH_OUT.read_text(encoding='utf-8') == (
        w.build_search(w.ROOT / 'runs'))


def test_threshold_table_repeats_the_test_on_the_searched_crash_model():
    text = w.build_threshold(w.ROOT / 'runs')
    panel = text[text.index(r'\textbf{D.'):]
    assert '$+5.5$ [$+3.1$, $+8.6$] & 10/11 & 0.003' in panel


def test_event_counts_are_totals_by_tier(tmp_path):
    data, path = tmp_path / 'data.csv', tmp_path / 'counts.csv'
    pd.DataFrame({'HB_Total': [5, 2], 'hb_candidate': [3, 2],
                  'hb_critical': [1, 0], 'hb_extreme': [1, 0],
                  'other': [9, 9]}).to_csv(data, index=False)
    w.save_event_counts(data, path)
    counts = pd.read_csv(path, index_col='tier')['events']
    assert counts.to_dict() == {'HB_Total': 7, 'hb_candidate': 5,
                                'hb_critical': 1, 'hb_extreme': 1}
