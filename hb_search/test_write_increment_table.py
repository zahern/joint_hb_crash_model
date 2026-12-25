"""The committed table must be what the committed run outputs produce."""
import pandas as pd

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
