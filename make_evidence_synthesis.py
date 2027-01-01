"""Build hb_evidence_synthesis.png: the four-dimension evidence-synthesis graphic.

The figure replaces the former single-panel "linkage verdict" framing.  It
summarises the four distinct scientific dimensions examined in the paper and
states the central qualification explicitly.  Values are qualitative summaries
of the tables already reported in the manuscript; no new estimates are created.
"""
import os
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))

DIMENSIONS = [
    (
        "Structural correspondence",
        "Partial overlap in selected variables; differing roadside and\n"
        "geometric terms; transfer penalties in both directions.",
        "Shared conditions do not imply interchangeable models.",
        "#1f6f8b",
    ),
    (
        "Residual dependence",
        "Positive association after conditioning on observed covariates\n"
        "and across hard-braking severity tiers.",
        "Shared unobserved influences; not proof of substitution.",
        "#2a7f62",
    ),
    (
        "Predictive contribution",
        "Geometry-predicted gain disappears with free segment length;\n"
        "observed gain is small and severity-dependent.",
        "Limited complementary screening value.",
        "#b5651d",
    ),
    (
        "Geographic transferability",
        "Relative usefulness of severity tiers varies between\n"
        "South East Queensland and other regions.",
        "Local validation required; no general surrogate.",
        "#8c4a6b",
    ),
]

CONCLUSION = (
    "Hard-braking events provide evidence of road-safety conditions, but the reported results "
    "do not establish their interchangeability with crash-frequency observations."
)


def main():
    fig = plt.figure(figsize=(13.2, 5.4), facecolor="white")
    fig.subplots_adjust(left=0.015, right=0.985, top=0.86, bottom=0.16)

    xs = [0.015, 0.255, 0.495, 0.735]
    w, h = 0.235, 0.58
    y = 0.27
    for x, (title, finding, reading, color) in zip(xs, DIMENSIONS):
        ax = fig.add_axes([x, y, w, h])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        patch = FancyBboxPatch(
            (0.015, 0.02), 0.97, 0.96,
            boxstyle="round,pad=0.012,rounding_size=0.035",
            linewidth=1.2, edgecolor=color, facecolor="#f7f9fa",
            transform=ax.transAxes, clip_on=False,
        )
        ax.add_patch(patch)
        ax.text(0.5, 0.88, title, ha="center", va="center", fontsize=10.6,
                fontweight="bold", color=color, transform=ax.transAxes)
        finding_wrapped = "\n".join(line.strip() for line in finding.splitlines())
        finding_wrapped = textwrap.fill(finding_wrapped, width=34)
        reading_wrapped = textwrap.fill(reading, width=36)
        ax.text(0.5, 0.63, finding_wrapped, ha="center", va="center", fontsize=8.3,
                color="#222222", transform=ax.transAxes, linespacing=1.25)
        ax.text(0.5, 0.27, reading_wrapped, ha="center", va="center", fontsize=8.4,
                style="italic", color="#333333", transform=ax.transAxes,
                linespacing=1.2)

    fig.text(0.5, 0.94, "Evidence for the relationship between hard-braking events and crash risk",
             ha="center", va="center", fontsize=13.2, fontweight="bold", color="#111111")
    fig.text(0.5, 0.905,
             "Four related but non-interchangeable dimensions of surrogate validity",
             ha="center", va="center", fontsize=9.4, color="#444444")

    axc = fig.add_axes([0.015, 0.035, 0.97, 0.115])
    axc.axis("off")
    axc.add_patch(FancyBboxPatch((0.0, 0.0), 1.0, 1.0,
                                 boxstyle="round,pad=0.008,rounding_size=0.04",
                                 linewidth=1.0, edgecolor="#333333",
                                 facecolor="#eef3f5", transform=axc.transAxes,
                                 clip_on=False))
    axc.text(0.5, 0.5, textwrap.fill(CONCLUSION, width=132), ha="center", va="center", fontsize=10.2,
             fontweight="bold", color="#1b1b1b", transform=axc.transAxes)

    out = os.path.join(HERE, "hb_evidence_synthesis.png")
    fig.savefig(out, dpi=220, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
