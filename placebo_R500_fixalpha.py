"""Searched-level placebo at R = 500 draws, alpha pinned at 6.934048.

The draw count of the manuscript's reported figure; ~6,000-7,200 s per
replicate, so it runs as one process per replicate on the HPC:

    python placebo_R500_fixalpha.py --reps 1 --seed 20261127 \
        --per-rep-dir _placebo_R500_fixalpha

then ``merge_r500.py`` concatenates the per-replicate CSVs into
``placebo_searched_r500.csv``.
"""
import sys

import placebo_searched

if __name__ == "__main__":
    argv = sys.argv[1:] or ["--draws", "500", "--dispersion", "pin",
                            "--reps", "1",
                            "--out", "placebo_R500_rep.csv",
                            "--per-rep-dir", "_placebo_R500_fixalpha"]
    if "--draws" not in argv:
        argv += ["--draws", "500"]
    raise SystemExit(placebo_searched.main(argv))
