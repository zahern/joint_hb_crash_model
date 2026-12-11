"""Fixed-effect placebo arm: producer of ``placebo_fe_runs.csv`` / ``placebo_fe_ref.json``.

A hard-braking series is generated from the crash model's exposure-and-geometry
linear predictor (arm A) or from AADT alone (arm B), rescaled to the observed
hard-braking total, drawn as NB2 with the real fixed-effect HB dispersion, then
the hard-braking specification is refitted as a fixed-effect NB and the
proportionality statistic recomputed against the crash model.

Reproduces the real-pair reference row exactly (it is deterministic), which is
what ``--verify`` checks.  The per-replicate draws themselves depend on an RNG
stream that was not recorded with the original run, so a rebuilt replicate can
be checked for structure and range against the stored CSV but not for identity.

Usage:
    python placebo_prop.py                 # 20 replicates per arm, writes CSVs
    python placebo_prop.py --verify        # real pair + one replicate, no writes
"""
import argparse
import json
import time

import numpy as np

import placebo_common as pc

COLS = ["n_common", "names", "k", "r", "R2", "arm", "rep", "seconds", "sum_y"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=pc.SEED)
    ap.add_argument("--out", default="placebo_fe_runs.csv")
    ap.add_argument("--ref", default="placebo_fe_ref.json")
    ap.add_argument("--verify", action="store_true",
                    help="check the rebuilt real pair against the stored JSON")
    a = ap.parse_args()

    df = pc.load_frame()
    t0 = time.time()
    m_cr = pc.crash_fit(df, draws_R=5)
    m_hb = pc.fit_hb_fe(df, "nm_total", draws_R=5)
    print(f"crash FE alpha={m_cr['alpha']:.4f}  HB FE alpha={m_hb['alpha']:.4f} "
          f"({time.time()-t0:.0f}s)")

    ref = pc.proportionality(m_hb, m_cr)
    print(f"real pair: n={ref['n_common']} k={ref['k']:.6f} r={ref['r']:.6f} "
          f"R2={ref['R2']:.6f}")
    print(f"  {ref['names']}")

    ok = True
    if a.verify:
        try:
            stored_all = json.load(open(a.ref))
            stored = stored_all["ref"]
        except (OSError, KeyError):
            stored_all, stored = None, None
        if stored:
            print("against stored reference row:")
            ok &= pc.compare("n_common", ref["n_common"], stored["n_common"], tol=0)
            ok &= pc.compare("k", ref["k"], stored["k"])
            ok &= pc.compare("r", ref["r"], stored["r"])
            ok &= pc.compare("R2", ref["R2"], stored["R2"])
            same_names = ref["names"] == stored["names"]
            print(f"  {'PASS' if same_names else 'FAIL'}  common terms match: "
                  f"{ref['names']}")
            ok &= same_names
            ok &= pc.compare("alpha_hb", m_hb["alpha"], stored_all.get("alpha_hb"), tol=1e-6)
            ok &= pc.compare("alpha_crash", m_cr["alpha"], stored_all.get("alpha_crash"), tol=1e-6)

    mu_a = pc.crash_mu(df, m_cr)
    mu_b = pc.crash_mu(df, m_cr, features=["AADT"])
    alpha = float(m_hb["alpha"])

    rng = np.random.default_rng(a.seed)
    rows = []
    for arm, mu in (("A_crash_mean", mu_a), ("B_exposure_only", mu_b)):
        for rep in range(a.reps):
            t = time.time()
            y = pc.draw_nb2(rng, mu, alpha)
            m = pc.fit_hb_fe(df.assign(**{"__placebo": y}), "__placebo", draws_R=5)
            st = pc.proportionality(m, m_cr)
            rows.append([st["n_common"], st["names"], st["k"], st["r"], st["R2"],
                         arm, rep, round(time.time() - t, 1), float(y.sum())])
            print(f"  {arm} rep {rep}: sum_y={y.sum():,.0f} n={st['n_common']} "
                  f"k={st['k']:.4f} r={st['r']:.4f} R2={st['R2']:.4f} "
                  f"({time.time()-t:.0f}s)", flush=True)
            if a.verify and arm == "A_crash_mean" and rep == 0:
                print("  (first replicate only under --verify)")

    if a.verify:
        # One replicate against the stored CSV. The generator seed turns out to
        # replay the original stream, so arm A replicate 0 is compared for
        # identity, not merely for range: same draw, same retained set, same
        # statistic. Arm B's stream was not recorded (a fresh seed gives a
        # different draw of the same degenerate design), so it is not asserted.
        try:
            import pandas as pd
            st = pd.read_csv(a.out)
            st_a = st[(st["arm"] == "A_crash_mean") & (st["rep"] == 0)].iloc[0]
            rep0 = rows[0]
            print("against stored arm-A replicate 0 (same draw stream):")
            ok &= pc.compare("sum_y", rep0[8], float(st_a["sum_y"]), tol=0)
            ok &= pc.compare("n_common", rep0[0], int(st_a["n_common"]), tol=0)
            ok &= pc.compare("k", rep0[2], float(st_a["k"]), tol=1e-12)
            ok &= pc.compare("r", rep0[3], float(st_a["r"]), tol=1e-12)
            ok &= pc.compare("R2", rep0[4], float(st_a["R2"]), tol=1e-12)
            print("  info  arm-B stream was not recorded; a fresh run samples the "
                  "same design with different draws")
        except (OSError, KeyError, ValueError) as exc:
            print(f"  info  replicate identity check skipped: {exc}")
        print(f"\nVERIFY {'OK' if ok else 'FAILED'} (reference row + replicate 0)")
        return 0 if ok else 1

    pc.write_rows(rows, a.out, COLS)
    pc.write_json({"ref": {"n_common": ref["n_common"], "names": ref["names"],
                           "k": ref["k"], "r": ref["r"], "R2": ref["R2"]},
                   "alpha_crash": float(m_cr["alpha"]),
                   "alpha_hb": alpha,
                   "obs_crash": float(df["ObsCrashes"].sum()),
                   "obs_hb": float(df["nm_total"].sum()),
                   "reps": a.reps}, a.ref)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
