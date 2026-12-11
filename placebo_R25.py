"""Searched-level placebo at R = 25 draws, dispersion PROFILED.

This is the first searched-level run (``_placebo_R25/placebo_R25.csv`` in the
original); the table uses the pinned variant in ``placebo_R25_fixalpha.py``.
Kept because profiling the placebo's own alpha is the diagnostic reported in
the manuscript's note.
"""
import placebo_searched

if __name__ == "__main__":
    raise SystemExit(placebo_searched.main(
        ["--draws", "25", "--dispersion", "profile", "--reps", "3",
         "--out", "placebo_searched_r25_profiled.csv"]))
