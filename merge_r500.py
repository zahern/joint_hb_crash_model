"""Merge the per-replicate R = 500 placebo outputs into one run CSV."""
import glob
import os
import shutil

import pandas as pd

D = r"C:\Windows\Temp\_placebo_R500_fixalpha"
P = ("//hpc-fs.qut.edu.au/ahernz/test_runs_tours/demand_/paper/"
     "Unofficial_Transportation_Research_Board__TRB__LaTeX_template")

files = sorted(glob.glob(os.path.join(D, "placebo_R500_rep*.csv")))
print(f"found {len(files)} replicate files")
N_EXPECTED = int(os.environ.get("N_EXPECTED", "6"))
if len(files) != N_EXPECTED:
    raise SystemExit(f"expected {N_EXPECTED} replicate CSVs, found {len(files)}")

df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
df = df.sort_values("rep").reset_index(drop=True)
out = os.path.join(D, "placebo_R500_fixalpha.csv")
df.to_csv(out, index=False)
shutil.copy(out, os.path.join(P, "placebo_searched_r500.csv"))

cols = [c for c in ("rep", "n_common", "k", "r", "R2", "p_hb", "z_hb", "bic",
                    "seconds", "se_src") if c in df.columns]
print(df[cols].to_string(index=False))
print(f"\nmedian r = {df['r'].median():.5f}  range [{df['r'].min():.5f}, "
      f"{df['r'].max():.5f}]  R2 median = {df['R2'].median():.4f}  "
      f"k median = {df['k'].median():.4f}")
print(f"n_common values: {sorted(df['n_common'].unique())}")
print(f"total seconds: {df['seconds'].sum():.0f}")
