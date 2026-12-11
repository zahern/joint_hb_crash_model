"""Searched-level placebo at R = 25 draws, alpha pinned at 6.934048.

Producer of ``placebo_searched_r25.csv`` (panel (b) of the placebo calibration
table) and ``placebo_searched_ref.json``.
"""
import placebo_searched

if __name__ == "__main__":
    raise SystemExit(placebo_searched.main(
        ["--draws", "25", "--dispersion", "pin", "--reps", "3",
         "--out", "placebo_searched_r25.csv",
         "--ref", "placebo_searched_ref.json"]))
