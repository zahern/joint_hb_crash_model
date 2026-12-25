#!/usr/bin/env python3
"""Write the hard-braking tables from the run outputs: tab_hb_increment.tex,
tab_hb_threshold.tex and tab_threshold_search.tex.

Usage: python -m hb_search.write_increment_table
"""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'near_miss_hb_ecf_year.csv'
OUT = ROOT / 'tab_hb_increment.tex'
THRESHOLD_OUT = ROOT / 'tab_hb_threshold.tex'
SEARCH_OUT = ROOT / 'tab_threshold_search.tex'
TIERS = [('total', 'All hard braking', 'HB_Total'),
         ('candidate', 'Candidate', 'hb_candidate'),
         ('critical', 'Critical-Likely', 'hb_critical'),
         ('extreme', 'Extreme', 'hb_extreme')]
# Table order and wording of tab_candidate_vars.tex.
VARIABLES = {
    'AADT': 'Annual Avg Daily Traffic (AADT)', 'SL': 'Speed Limit (km/h)',
    'NL': 'Number of Lanes', 'SKD_SP': 'Skid Resistance Present',
    'CU_MOD': 'Curvature: Moderate', 'CU_SHA': 'Curvature: Sharp',
    'CU_VSHA': 'Curvature: Very Sharp', 'DEL_P': 'Delineation Posts Present',
    'IC': 'Intersection Conflict Present', 'IP': 'Intersection Present',
    'MEDPM': 'Median Present', 'MEDSFBar': 'Median Safety Barrier',
    'PA_COM1': 'Parking Access (Commercial)',
    'PSPS1T24': r'Posted Speed Compliance: 1--24\%',
    'PSPSNIL': r'Posted Speed Compliance: nil\%',
    'PSDSG24': r'Speed Differential: $>$24\%',
    'PSDS1T24': r'Speed Differential: 1--24\%',
    'PSDSNIL': r'Speed Differential: nil\%',
    'IV_VL': 'Interaction Volume: Very Low',
    'IV_L': 'Interaction Volume: Low', 'IV_M': 'Interaction Volume: Medium',
    'RSPSDL5': r'Roadside Severity: Pole $\leq$5m',
    'RSDSDL1': r'Roadside Severity: Ditch $\leq$1m',
    'RSDSDG10': r'Roadside Severity: Ditch $>$10m',
    'RSDSO': 'Roadside Severity: Other',
    'RSPSDL1': r'Roadside Severity: Pole $\leq$1m',
    'RSDSDL5': r'Roadside Severity: Ditch $\leq$5m',
    'RSPSDL10': r'Roadside Severity: Pole $\leq$10m',
    'RSDSDL10': r'Roadside Severity: Ditch $\leq$10m',
    'RSPSDG10': r'Roadside Severity: Pole $>$10m'}
PREDICTED = [
    ('predHB | fixed exposure', 'Predicted HB, length fixed at 1'),
    ('free exposure | fixed exposure', 'Free length only (no HB)'),
    ('predHB | free exposure', 'Predicted HB, length free'),
]
OBSERVED = [
    ('H0-G0', 'Observed HB, length fixed at 1'),
    ('G1-G0', 'Free length only (no HB)'),
    ('H1-G1', 'Observed HB, length free'),
]


def _num(x, digits):
    text = f'{abs(x):,.{digits}f}'.replace(',', '{,}')
    sign = '-' if x < 0 else '+'
    return f'${sign}{text}$'


def region_interval(loo, key, draws=20000, seed=0):
    """95% interval for the pooled per-segment gain, resampling whole LGAs."""
    n = loo['n'].to_numpy(dtype=float)
    total = loo[key].to_numpy(dtype=float) * n
    pick = np.random.default_rng(seed).integers(0, len(n), (draws, len(n)))
    return np.percentile(total[pick].sum(1) / n[pick].sum(1), [2.5, 97.5])


def sign_flip_p(loo, key):
    """Exact two-sided p: flip the sign of whole-LGA total gains."""
    total = loo[key].to_numpy(dtype=float) * loo['n'].to_numpy(dtype=float)
    signs = np.array(list(product((1, -1), repeat=len(total))))
    return float(np.mean(np.abs(signs @ total) >= abs(total.sum()) - 1e-9))


def paired(a, b, key):
    """Per-LGA difference a - b, matched by LGA name."""
    m = a[['lga', 'n', key]].merge(b[['lga', 'n', key]], on=['lga', 'n'],
                                   validate='one_to_one', suffixes=('', '_b'))
    if len(m) != len(a) or len(a) != len(b):
        raise ValueError('the runs do not cover the same LGAs and segments')
    m[key] = m[key] - m.pop(f'{key}_b')
    return m


def save_event_counts(data, path):
    """Store the events per tier: the segment table itself is not public."""
    counts = pd.read_csv(data, usecols=[c for _, _, c in TIERS]).sum()
    counts[[c for _, _, c in TIERS]].astype(int).rename_axis('tier').rename(
        'events').to_csv(path)


def build_threshold(runs):
    """Held-out gain by braking threshold, free segment length."""
    runs, key = Path(runs), 'H1-G1'
    counts = pd.read_csv(runs / 'threshold_four_arm' / 'event_counts.csv',
                         index_col='tier')['events']
    folder = {name: runs / 'threshold_four_arm' / name for name in
              ('candidate', 'critical', 'extreme', 'critical_beyond_total',
               'extreme_beyond_total')}
    folder['total'] = runs / 'proxy_four_arm'
    loo = {k: pd.read_csv(v / 'leave_one_lga_out.csv')
           for k, v in folder.items()}
    searched = {k: pd.read_csv(runs / 'threshold_searched_crash' / k
                               / 'leave_one_lga_out.csv')
                for k in ('total', 'critical', 'extreme',
                          'critical_beyond_total')}

    def regions(d):
        low, high = 1000 * region_interval(d, key)
        mean = 1000 * (d[key] * d['n']).sum() / d['n'].sum()
        return (f'{_num(mean, 1)} [{_num(low, 1)}, {_num(high, 1)}] & '
                f'{int((d[key] > 0).sum())}/{len(d)} & '
                f'{sign_flip_p(d, key):.3f}')

    def repeats(name):
        s = pd.read_csv(folder[name] / 'summary.csv').set_index(
            ['contrast', 'scheme'])
        return ' & '.join(_num(1000 * s.loc[(key, scheme), 'mean'], 1)
                          for scheme in ('random', 'lga_grouped'))

    def heading(text):
        return r'\multicolumn{7}{l}{\textbf{' + text + r'}}\\'

    lines = [
        '% auto-generated by hb_search/write_increment_table.py',
        r'\begin{table}[!ht]', r'\centering',
        r'\caption{Does a stricter braking threshold predict crashes better? '
        r'Held-out log-score gain per segment ($\times10^{-3}$)}'
        r'\label{tab:hb-threshold}\small',
        r'\begin{tabular}{lrrrrrr}', r'\toprule',
        r'Hard-braking rate & Events & Random & Grouped & '
        r'Leave-one-LGA-out [95\%] & LGAs $>0$ & $p$\\', r'\midrule',
        heading('A. Added to geometry, traffic and free length')]
    for name, label, column in TIERS:
        events = f'{int(counts[column]):,}'.replace(',', '{,}')
        lines.append(f'{label} & {events} & {repeats(name)} & '
                     f'{regions(loo[name])}\\\\')
    lines += [r'\midrule', heading('B. Added on top of all hard braking')]
    for name, label, _ in TIERS[2:]:
        run = f'{name}_beyond_total'
        lines.append(f'{label} & & {repeats(run)} & {regions(loo[run])}\\\\')
    lines += [r'\midrule',
              heading('C. Used instead of all hard braking (paired difference)')]
    for name, label, _ in TIERS[2:]:
        diff = paired(loo[name], loo['total'], key)
        lines.append(f'{label} & & & & {regions(diff)}\\\\')
    lines += [r'\midrule', heading(
        r'D. As above, with the searched crash variables of '
        r'\Cref{tab:threshold-search}')]
    for label, d in (
            ('All hard braking', searched['total']),
            ('Critical-Likely', searched['critical']),
            ('Extreme', searched['extreme']),
            ('Critical-Likely, on top of all',
             searched['critical_beyond_total']),
            ('Critical-Likely, instead of all',
             paired(searched['critical'], searched['total'], key))):
        lines.append(f'{label} & & & & {regions(d)}\\\\')
    lines += [
        r'\bottomrule', r'\end{tabular}', '',
        r'\footnotesize{'
        + f'{int(loo["total"]["n"].sum()):,}'.replace(',', '{,}')
        + r' covered segments; same rows and folds in every row. Rates enter '
        r'as $\log(1+\text{events per km})$. Random and Grouped are means over '
        r'the completed repeats (at most 30). The interval resamples whole '
        r'LGAs; $p$ is an exact two-sided sign-flip test over the 11 LGAs, '
        r'not adjusted for the number of tiers. The variables of panel D were '
        r'selected on all covered segments, so it checks the sensitivity to '
        r'the crash model and is not independent. The comparison was made after '
        r'the result for all hard braking was known, so it is exploratory.}',
        r'\end{table}']
    return '\n'.join(lines) + '\n'


def build_search(runs):
    """Winning variables by response, with their overlap and transfer."""
    folder = Path(runs) / 'threshold_search'
    table = pd.read_csv(folder / 'searches.csv')
    transfer = pd.read_csv(folder / 'spec_transfer.csv').set_index(
        ['specification', 'fitted_to'])['delta_bic']
    names, crash = ['HB_Total', 'hb_critical', 'ObsCrashes'], 'ObsCrashes'
    chosen, seeds, length = {}, {}, {}
    for name in names:
        runs_of = table[table['response'] == name]
        ok = runs_of[runs_of['status'] == 'ACCEPT']
        if ok.empty:
            raise ValueError(f'no accepted search for {name}')
        win = ok.loc[ok['penalised_bic'].idxmin()]
        chosen[name] = set(win['features'].split())
        length[name] = win['length_elasticity']
        same = sum(set(f.split()) == chosen[name] for f in ok['features'])
        seeds[name] = f'{same}/{len(runs_of)}'

    def line(label, cells):
        return f'{label} & ' + ' & '.join(cells) + r'\\'

    def shared(name):
        both = len(chosen[name] & chosen[crash])
        either = len(chosen[name] | chosen[crash])
        return f'{both} of {either} ({both / either:.2f})'

    lines = [
        '% auto-generated by hb_search/write_increment_table.py',
        r'\begin{table}[!ht]', r'\centering',
        r'\caption{Variables selected for each count on covered segments with '
        r'the length coefficient estimated}\label{tab:threshold-search}\small',
        r'\begin{tabular}{lccc}', r'\toprule',
        r'& All hard braking & Critical-Likely & Crashes\\', r'\midrule']
    used = set().union(*chosen.values())
    for code, label in VARIABLES.items():
        if code in used:
            lines.append(line(label, [
                r'$\checkmark$' if code in chosen[n] else '---'
                for n in names]))
    hb = names[:2]
    lines += [
        r'\midrule',
        line('Variables selected', [str(len(chosen[n])) for n in names]),
        line('Length coefficient', [f'{length[n]:.2f}' for n in names]),
        line('Seeds finding this model', [seeds[n] for n in names]),
        line('Shared with the crash model (Jaccard)',
             [shared(n) for n in hb] + ['']),
        line(r'Its variables fitted to crashes ($\Delta$BIC)',
             [_num(transfer[(n, crash)], 1) for n in hb] + ['']),
        line(r'Crash variables fitted to it ($\Delta$BIC)',
             [_num(transfer[(crash, n)], 1) for n in hb] + ['']),
        r'\bottomrule', r'\end{tabular}', '',
        r'\footnotesize{7{,}147 covered segments; segment length is in every '
        r'model with an estimated coefficient. Differential evolution over '
        r'the 30 candidates of \Cref{tab:candidate-vars}, with the penalised '
        r'BIC of the published search. Every winner was refitted with '
        r'\texttt{metacountregressor} (version recorded in '
        r'\texttt{runs/threshold\_search/manifest.json}) and gave the same '
        r'log-likelihood. $\Delta$BIC is measured against the variables '
        r'selected for the count being fitted. Selection used all covered '
        r'segments, so the table compares specifications and is not held-out '
        r'evidence.}', r'\end{table}']
    return '\n'.join(lines) + '\n'


def build(runs):
    runs = Path(runs)
    control = runs / 'predicted_hb_control' / 'full_year'
    full = pd.read_csv(control / 'in_sample.csv').set_index('contrast')
    lga = pd.read_csv(control / 'leave_one_lga_out.csv').set_index('contrast')
    arms = pd.read_csv(runs / 'proxy_four_arm' / 'summary.csv').set_index(
        ['contrast', 'scheme'])
    loo = pd.read_csv(runs / 'proxy_four_arm' / 'leave_one_lga_out.csv')
    lines = [
        '% auto-generated by hb_search/write_increment_table.py',
        r'\begin{table}[!ht]', r'\centering',
        r'\caption{What hard braking adds to the crash model once segment '
        r'length is not forced to unit elasticity}'
        r'\label{tab:hb-increment}\small',
        r'\begin{tabular}{lrrrr}', r'\toprule',
        r'\multicolumn{5}{l}{\textbf{A. Geometry-predicted HB}}\\',
        r'Term added & LR & $\Delta$BIC & $\Delta$LL per LGA & LGAs $>0$\\',
        r'\midrule']
    for key, label in PREDICTED:
        a, b = full.loc[key], lga.loc[key]
        lr = f'{a.lr:,.1f}'.replace(',', '{,}')
        lines.append(
            f'{label} & {lr} & {_num(a.delta_bic, 1)} & '
            f'{_num(b.mean_gain_per_group, 1)} & '
            f'{int(b.groups_positive)}/{int(b.groups)}\\\\')
    lines += [
        r'\midrule', r'\multicolumn{5}{l}{\textbf{B. Observed HB, covered '
        r'segments: held-out log-score gain per segment ($\times10^{-3}$)}}'
        r'\\', r'Term added & Random & Region-grouped & Leave-one-LGA-out '
        r'& LGAs $>0$\\', r'\midrule']
    for key, label in OBSERVED:
        cells = []
        for scheme in ('random', 'lga_grouped'):
            r = arms.loc[(key, scheme)]
            cells.append(f'{_num(1000 * r["mean"], 2)} '
                         f'({int(r.splits_positive)}/{int(r.splits)})')
        one = arms.loc[(key, 'leave_one_lga_out')]
        cells.append(_num(1000 * one['mean'], 2))
        cells.append(f'{int((loo[key] > 0).sum())}/{len(loo)}')
        lines.append(f'{label} & ' + ' & '.join(cells) + r'\\')
    n = int(loo['n'].sum())
    low, high = 1000 * region_interval(loo, 'H1-G1')
    lines += [
        r'\bottomrule', r'\end{tabular}', '',
        r'\footnotesize{Panel A: full-year table; LR and $\Delta$BIC on all '
        f'{int(full["n"].iloc[0]):,} segments'.replace(',', '{,}')
        + r' with the raw predicted count, $\Delta$LL from leave-one-LGA-out '
        r'fits with its $\log(1+\cdot)$. Panel B: '
        + f'{n:,}'.replace(',', '{,}')
        + r' covered segments, identical folds for every model; brackets give '
        r'the repeats with a positive gain, out of those completed. Repeats '
        r'reuse the same segments and are a stability check, not independent '
        r'tests; resampling whole LGAs gives the last row a leave-one-LGA-out '
        f'95\\% interval of {_num(low, 1)} to {_num(high, 1)}. '
        r"``Free length only'' is measured against the fixed-length "
        r'model; the last row of each panel is measured against the '
        r'free-length model.}', r'\end{table}']
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    if DATA.is_file():
        save_event_counts(
            DATA, ROOT / 'runs' / 'threshold_four_arm' / 'event_counts.csv')
    for path, text in ((OUT, build(ROOT / 'runs')),
                       (THRESHOLD_OUT, build_threshold(ROOT / 'runs')),
                       (SEARCH_OUT, build_search(ROOT / 'runs'))):
        path.write_text(text, encoding='utf-8', newline='\n')
        print(text)
