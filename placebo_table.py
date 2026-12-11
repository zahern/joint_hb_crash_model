"""Build the supplement table of placebo calibrations of the proportionality
statistic directly from the run CSVs.

The table is *generated*: every number in `hb_placebo_calibration.tex` is a
statistic of the recorded replicate outcomes in `placebo_fe_runs.csv` and
`placebo_searched_r25.csv` / `placebo_searched_r500.csv`, with the real-pair
references read from `placebo_fe_ref.json`, `placebo_searched_ref.json` and
`hb_proportionality.csv`. Nothing is transcribed by hand.

Construction held fixed across arms: a hard-braking series generated from the
crash model's standardised fixed-effect linear predictor (exposure + geometry
only), rescaled so sum(mu) equals the observed hard-braking total, drawn as
NB2 with alpha = the real hard-braking fit (70.538 fixed-effect; 6.934048
searched), then the hard-braking specification is refitted and the statistic
recomputed with mixed_coefficient_proportionality's rule (common terms jointly
significant at p < 0.10 in both models, k = sum(b_hb b_cr)/sum(b_hb^2)).

Producers:
  fixed-effect arm      C:\\Windows\\Temp\\placebo_prop.py
  searched R = 25       C:\\Windows\\Temp\\placebo_R25_fixalpha.py
  searched R = 500      C:\\Windows\\Temp\\placebo_R500_fixalpha.py

Usage:  python placebo_table.py        (writes .csv and .tex next to itself)
"""
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
J = lambda fn: os.path.join(HERE, fn)


def _read(fn):
    p = J(fn)
    if not os.path.exists(p):
        raise SystemExit(f"missing run file: {p}")
    return pd.read_csv(p)


def summarise(df_, label, panel, draws, dispersion, real_r):
    """Reduce one arm's replicate rows to the numbers the table prints."""
    g = df_.dropna(subset=["r"])
    return {
        "panel": panel,
        "calibration": label,
        "draws_R": draws,
        "dispersion": dispersion,
        "reps": int(len(df_)),
        "reps_usable": int(len(g)),
        "n_common": ",".join(str(x) for x in sorted({int(v) for v in g["n_common"]}))
                     if len(g) else "--",
        "k_med": float(g["k"].median()) if len(g) else np.nan,
        "r_med": float(g["r"].median()) if len(g) else np.nan,
        "r_min": float(g["r"].min()) if len(g) else np.nan,
        "r_max": float(g["r"].max()) if len(g) else np.nan,
        "R2_med": float(g["R2"].median()) if len(g) else np.nan,
        "share_above_real": float((g["r"] > real_r).mean() * 100) if len(g) else np.nan,
        "real_r": float(real_r),
    }


def real_row(label, ncommon, k, r, R2, panel, draws, dispersion):
    return {"panel": panel, "calibration": label, "draws_R": draws,
            "dispersion": dispersion, "reps": 1, "reps_usable": 1,
            "n_common": str(int(ncommon)), "k_med": k, "r_med": r,
            "r_min": r, "r_max": r, "R2_med": R2, "share_above_real": np.nan,
            "real_r": r}


fe_runs = _read("placebo_fe_runs.csv")
fe_ref = json.load(open(J("placebo_fe_ref.json")))
se_r25 = _read("placebo_searched_r25.csv")
se_r500 = _read("placebo_searched_r500.csv")
se_ref = json.load(open(J("placebo_searched_ref.json")))
prop = pd.read_csv(J("hb_proportionality.csv")).set_index("test")
prof_path = J("placebo_searched_profiled.json")
prof = json.load(open(prof_path))["profiled_rep0"] if os.path.exists(prof_path) else None

alpha_fix = float(se_r25["alpha_fit"].iloc[0])
fe_real = fe_ref["ref"]
sr = se_ref["ref"]
pinned = f"{alpha_fix:.3f} (pinned)"

rows = [
    # (a) fixed-effect level
    real_row("Real pair (hard-braking searched spec vs full crash model)",
             fe_real["n_common"], fe_real["k"], fe_real["r"], fe_real["R2"],
             "fixed", np.nan, "estimated"),
    summarise(fe_runs[fe_runs["arm"] == "A_crash_mean"],
              "Placebo: crash mean (exposure + geometry)", "fixed", np.nan,
              "estimated", fe_real["r"]),
    summarise(fe_runs[fe_runs["arm"] == "B_exposure_only"],
              "Placebo: AADT only", "fixed", np.nan, "estimated", fe_real["r"]),
    # (b) searched level, R = 25
    real_row("Real pair", sr["n_common"], sr["k"], sr["r"], sr["R2"],
             "searched", int(se_ref["R"]), "profiled"),
    summarise(se_r25, "Placebo", "searched", int(se_r25["R"].iloc[0])
              if "R" in se_r25 else 25, pinned, sr["r"]),
    # (c) searched level, R = 500 (the draw count of the manuscript figure)
    real_row("Real pair", float(prop.loc["searched", "n_common"]),
             float(prop.loc["searched", "k"]), float(prop.loc["searched", "r"]),
             float(prop.loc["searched", "R2"]), "searched", 500, "profiled"),
    summarise(se_r500, "Placebo", "searched", int(se_r500["R"].iloc[0])
              if "R" in se_r500 else 500, pinned, float(prop.loc["searched", "r"])),
]

res = pd.DataFrame(rows)
res.to_csv(J("hb_placebo_calibration.csv"), index=False)


def _r_cell(row, digits=4):
    lo, hi = row["r_min"], row["r_max"]
    if not np.isfinite(lo):
        return "--"
    if abs(hi - lo) < 0.5 * 10 ** (-digits):
        return f"{row['r_med']:.{digits}f}"
    return f"{row['r_med']:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def _ncom(cell):
    """'3' or '3,4' -> '$3$' / '$\\{3,4\\}$' (set of retained set sizes)."""
    vals = str(cell).split(",")
    return f"${vals[0]}$" if len(vals) == 1 else "$\\{" + ",".join(vals) + "\\}$"


def _rows(panel, draws):
    d = res[res["panel"] == panel]
    if not np.isnan(draws):
        d = d[d["draws_R"] == draws]
    out = []
    for _, r in d.iterrows():
        out.append(" & ".join([
            r["calibration"],
            f"{int(r['reps_usable'])}" if int(r["reps_usable"]) == int(r["reps"])
            else f"{int(r['reps_usable'])}/{int(r['reps'])}",
            _ncom(r["n_common"]),
            "--" if not np.isfinite(r["k_med"]) else f"{r['k_med']:.3f}",
            _r_cell(r),
            "--" if not np.isfinite(r["R2_med"]) else f"{r['R2_med']:.4f}",
            "--" if not np.isfinite(r["share_above_real"]) else
            f"{r['share_above_real']/100*int(r['reps_usable']):.0f}/"
            f"{int(r['reps_usable'])}",
        ]) + r"\\")
    return "\n".join(out)


def _panel(title):
    return (r"\multicolumn{7}{l}{\emph{" + title + r"}}\\" + "\n" + r"\addlinespace")


n500 = res[(res["panel"] == "searched") & (res["draws_R"] == 500) &
           res["share_above_real"].notna()]["reps_usable"]
n500 = int(n500.iloc[0]) if len(n500) else 0

note = [
    "Placebo responses are generated from the crash model's standardised "
    "fixed-effect linear predictor (exposure and geometry only), rescaled to the "
    f"observed hard-braking total ({fe_ref['obs_hb']:,.0f} events) and drawn as "
    f"NB2 with $\\alpha={fe_ref['alpha_hb']:.3f}$ at the fixed-effect level and "
    f"$\\alpha={alpha_fix:.6f}$ (the real searched hard-braking estimate) at the "
    "searched level; the hard-braking specification is then refitted to the "
    "placebo series and the proportionality statistic recomputed with the same "
    "rule as the real pair (common terms jointly significant at $p<0.10$ in both "
    "models, $k=\\sum b_{\\mathrm{hb}}b_{\\mathrm{cr}}/\\sum b_{\\mathrm{hb}}^2$).",
    "$n_{\\mathrm{com}}$ is the size of the retained common set in each replicate "
    "(a set, where replicates differ); $r$ is given as median [min, max] over "
    "replicates, and the last column counts replicates whose $r$ exceeds the real "
    "pair at the same level and draw count. Reps shows usable/total where some "
    "replicates retain fewer than two jointly significant common terms: a two-term "
    "set fits its points exactly and returns $r=1$ by construction, so the "
    "AADT-only arm is read from its spread rather than its median.",
    "The real searched pair profiles its dispersion; at both draw counts that "
    f"estimate is {alpha_fix:.3f}, the value pinned in the placebo rows, so the "
    "placebo replicates are evaluated at the null's own dispersion.",
]
if prof is not None:
    note.append(
        "Profiling the dispersion on the placebo is uninformative: at $R=25$ "
        f"(replicate 0) it returns $\\hat\\alpha={prof['alpha_fit']:,.1f}$ and "
        f"$r={prof['r']:.4f}$---the same three terms and the same gate---because "
        "the crash-derived mean is far more top-heavy than the observed "
        "hard-braking counts, while the draws carry "
        f"$\\alpha={alpha_fix:.2f}$ given their own mean.")

tex = "\n".join([
    r"\begin{table}[htbp]",
    r"\centering",
    r"\caption{Placebo calibration of the coefficient-proportionality statistic. "
    r"Each placebo run regenerates the hard-braking response from exposure and "
    r"geometry alone, so the two responses share no behavioural signal, and "
    r"recomputes the statistic that the searched specifications return on the "
    r"real pair.}"
    r"\label{tab:placebo_calibration}\small",
    r"\setlength{\tabcolsep}{4pt}",
    r"\begin{tabular}{@{}lrrrrrr@{}}",
    r"\toprule",
    r"Calibration & Reps & $n_{\mathrm{com}}$ & $k$ & $r$ & "
    r"$R^2_{\mathrm{prop}}$ & Replicates $>r_{\mathrm{real}}$ \\",
    r"\midrule",
    _panel(f"(a) Fixed-effect level: real pair $r = {fe_real['r']:.3f}$; "
           r"NB dispersion estimated"),
    _rows("fixed", np.nan),
    r"\midrule",
    _panel("(b) Searched level, $R = %d$ draws" % int(se_ref["R"])
           + r"; real pair profiles the dispersion, placebo pins it"),
    _rows("searched", int(se_ref["R"])),
    r"\midrule",
    _panel(r"(c) Searched level, $R = 500$ draws (the draw count of the reported "
           r"figure); as in (b)"),
    _rows("searched", 500),
    r"\bottomrule",
    r"\end{tabular}",
    r"\par\vspace{2pt}",
    r"{\raggedright\footnotesize " + " ".join(note) + r"\par}",
    r"\end{table}",
]) + "\n"

with open(J("hb_placebo_calibration.tex"), "w") as f:
    f.write(tex)

print(res[["panel", "calibration", "draws_R", "dispersion", "reps_usable",
           "n_common", "k_med", "r_med", "r_min", "r_max", "R2_med",
           "share_above_real"]].to_string(index=False))
print("\nwrote hb_placebo_calibration.csv / .tex")
for _, r in res.dropna(subset=["r_med"]).iterrows():
    print(f"  [{r['panel']}] {r['calibration']} R={r['draws_R']}: "
          f"r={r['r_med']:.5f} [{r['r_min']:.5f}, {r['r_max']:.5f}] "
          f"({int(r['reps_usable'])} usable)")
print(f"R=500 placebo replicates: {n500}")
