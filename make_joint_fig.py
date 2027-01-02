"""Build joint_hb_crash.png from joint_hb_crash.csv + joint_linkage.csv.

Local-only figure script (matplotlib, no jax/mcr needed). Re-run any time
the joint job refreshes its CSVs. See run_joint_hb_crash.pbs for the HPC job.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from exposure import LABEL_TEX  # the offset's label has one home


def main():
    jd = pd.read_csv(os.path.join(HERE, "joint_hb_crash.csv"))
    lk = pd.read_csv(os.path.join(HERE, "joint_linkage.csv")).iloc[0]

    order = ["Frank", "Gaussian", "Kimeldorf--Sampson", "Joe",
             "Gaussian-Joe mixture"]
    jd["model"] = pd.Categorical(jd["model"], categories=order, ordered=True)
    jd = jd.sort_values("model").reset_index(drop=True)
    short = ["Frank", "Gaussian", "Kimeldorf--\nSampson", "Joe", "Gauss--Joe\nmixture"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))

    # A: dBIC vs independence; negative is better.
    vals = jd["dBIC"].values
    colors = ["#1e8449" if v < 0 else "#c0392b" for v in vals]
    bars = ax1.bar(short, vals, color=colors)
    ax1.axhline(0, color="k", linewidth=0.8)
    ax1.set_yscale("symlog", linthresh=200.0)
    ax1.set_ylabel(r"$\Delta$BIC vs.\ independence (symlog)")
    ax1.set_title("(a) Joint HB--crash copula fit by family")
    lo, hi = float(np.min(vals)), float(np.max(vals))
    span = max(hi - lo, 1.0)
    off = 0.04 * span
    ax1.set_ylim(lo - 3 * off if lo < 0 else lo - off, hi + 3 * off if hi > 0 else hi + off)
    for b, v, n in zip(bars, vals, jd["nclip"].fillna(0).values):
        lab = f"{v:+,.0f}"
        if np.isfinite(n) and n > 0:
            lab += f"\n({int(n):,} floored)"
        ax1.text(b.get_x() + b.get_width() / 2,
                 v - off if v < 0 else v + off,
                 lab, ha="center", va="top" if v < 0 else "bottom", fontsize=8)

    # B: dependence summary (values from the refreshed CSV); no verdict language
    ax2.axis("off")
    n_neg = int((jd["dBIC"] < 0).sum())
    n_floor = int(jd["nclip"].fillna(0).sum())
    txt = (f"Best-fitting family: {lk['best_copula']}\n"
           f"theta: {lk['theta']}\n"
           f"dBIC = {lk['dBIC']:+,.1f}   LR = {lk['lr']:,.1f}   p = {lk['lr_p']}\n"
           f"residual Spearman rho = {lk['resid_spearman']:.3f} "
           f"(p = {lk['resid_p']:.2g}, n = {int(lk['n']):,})\n\n"
           f"{n_neg}/{len(jd)} families improve on independence\n"
           f"under the shared-floor rectangle likelihood\n"
           f"(total floored evaluations: {n_floor:,}).\n"
           f"Residual dependence is association, not proof of\n"
           f"structural equivalence or predictive substitution.")
    ax2.text(0.05, 0.95, txt, transform=ax2.transAxes, va="top", fontsize=10,
             family="monospace",
             bbox=dict(boxstyle="round", facecolor="#f8f9fa", edgecolor="#aaa"))
    ax2.set_title("(b) Dependence and fit summary")

    fig.suptitle("Joint HB--crash dependence (best-spec margins, N=10,780, "
                 + LABEL_TEX + ")", fontsize=11)
    fig.tight_layout()
    out = os.path.join(HERE, "joint_hb_crash.png")
    fig.savefig(out, dpi=150)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
