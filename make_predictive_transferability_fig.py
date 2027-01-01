"""Empirical predictive-transferability figure (Figure 3).

Panel A: paired held-out log-score gain from adding observed hard braking to
the crash model with segment-length elasticity estimated, by hard-braking
severity threshold in South East Queensland (leave-one-LGA-out validation).
Panel B: corresponding leave-one-LGA-out geographic-validation gains for
South East Queensland and Regional Queensland.

All estimates and intervals are read from the existing validation outputs:
- runs/proxy_four_arm and runs/threshold_four_arm/*/leave_one_lga_out.csv
- runs/regional_confirmation/summary.csv
The pooled mean and resampled-LGA interval use the same estimator as
hb_search/write_increment_table.py.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def region_interval(loo, key, draws=20000, seed=0):
    n = loo["n"].to_numpy(dtype=float)
    total = loo[key].to_numpy(dtype=float) * n
    pick = np.random.default_rng(seed).integers(0, len(n), (draws, len(n)))
    return np.percentile(total[pick].sum(1) / n[pick].sum(1), [2.5, 97.5])


def loo_summary(loo, key="H1-G1"):
    n = loo["n"].to_numpy(dtype=float)
    mean = 1000.0 * (loo[key].to_numpy(dtype=float) * n).sum() / n.sum()
    low, high = 1000.0 * region_interval(loo, key)
    return mean, low, high


def panel_a():
    root = os.path.join(HERE, "runs")
    paths = {
        "Total hard braking": os.path.join(root, "proxy_four_arm", "leave_one_lga_out.csv"),
        "Candidate": os.path.join(root, "threshold_four_arm", "candidate", "leave_one_lga_out.csv"),
        "Critical-Likely": os.path.join(root, "threshold_four_arm", "critical", "leave_one_lga_out.csv"),
        "Extreme": os.path.join(root, "threshold_four_arm", "extreme", "leave_one_lga_out.csv"),
    }
    return {name: loo_summary(pd.read_csv(path)) for name, path in paths.items()}


def panel_b():
    s = pd.read_csv(os.path.join(HERE, "runs", "regional_confirmation", "summary.csv"))
    # Leave-one-LGA-out validation only (not in-sample or level-re-estimated rows).
    names = {
        "total": "All hard braking",
        "critical": "Critical-Likely",
        "extreme": "Extreme",
    }
    out = {}
    for scope, label in [
        ("secondary: leave-one-LGA-out, regional", "Regional Queensland"),
        ("reference: leave-one-LGA-out, SEQ", "South East Queensland"),
    ]:
        out[label] = {}
        for key, name in names.items():
            row = s[(s["test"] == scope) & (s["threshold"] == key)].iloc[0]
            out[label][name] = (
                1000.0 * float(row["gain"]),
                1000.0 * float(row["low"]),
                1000.0 * float(row["high"]),
            )
    return out


def main():
    a = panel_a()
    b = panel_b()

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 9.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.25))

    colors_a = {
        "Total hard braking": "#0072B2",
        "Candidate": "#56B4E9",
        "Critical-Likely": "#D55E00",
        "Extreme": "#009E73",
    }
    order_a = ["Total hard braking", "Candidate", "Critical-Likely", "Extreme"]
    y1 = np.arange(len(order_a))[::-1]
    for yi, name in zip(y1, order_a):
        mean, low, high = a[name]
        ax1.errorbar(mean, yi, xerr=[[mean - low], [high - mean]],
                     fmt="o", color=colors_a[name], ecolor=colors_a[name],
                     elinewidth=1.2, capsize=3.2, markersize=5.5, lw=1.2)
    ax1.axvline(0, color="#444444", lw=0.9, ls="--", zorder=0)
    ax1.set_yticks(y1)
    ax1.set_yticklabels(order_a)
    ax1.set_ylim(-0.6, len(order_a) - 0.4)
    ax1.set_xlabel("Held-out log-score gain ($\\times 10^{-3}$ per segment)")
    ax1.set_title("(a) South East Queensland by severity threshold")
    ax1.grid(axis="x", color="#dddddd", lw=0.6, zorder=0)

    # Panel B: same categories across geographic validation units.
    order_b = ["All hard braking", "Critical-Likely", "Extreme"]
    ybase = np.arange(len(order_b))[::-1]
    offsets = {"South East Queensland": 0.14, "Regional Queensland": -0.14}
    marks = {"South East Queensland": "o", "Regional Queensland": "s"}
    colors_b = {"South East Queensland": "#0072B2", "Regional Queensland": "#E69F00"}
    for region in ["South East Queensland", "Regional Queensland"]:
        for yb, cat in zip(ybase, order_b):
            mean, low, high = b[region][cat]
            ax2.errorbar(mean, yb + offsets[region],
                         xerr=[[mean - low], [high - mean]],
                         fmt=marks[region], color=colors_b[region],
                         ecolor=colors_b[region], elinewidth=1.2,
                         capsize=3.2, markersize=5.2, lw=1.2,
                         label=region if yb == ybase[0] else None)
    ax2.axvline(0, color="#444444", lw=0.9, ls="--", zorder=0)
    ax2.set_yticks(ybase)
    ax2.set_yticklabels(order_b)
    ax2.set_ylim(-0.6, len(order_b) - 0.4)
    ax2.set_xlabel("Held-out log-score gain ($\\times 10^{-3}$ per segment)")
    ax2.set_title("(b) Leave-one-LGA-out geographic validation")
    ax2.grid(axis="x", color="#dddddd", lw=0.6, zorder=0)
    ax2.legend(frameon=False, loc="lower right", fontsize=8.2)

    fig.tight_layout()
    out_pdf = os.path.join(HERE, "hb_predictive_transferability.pdf")
    out_png = os.path.join(HERE, "hb_predictive_transferability.png")
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(out_png, dpi=180, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Panel A:", a)
    print("Panel B:", b)
    print("Wrote", out_pdf)


if __name__ == "__main__":
    main()
