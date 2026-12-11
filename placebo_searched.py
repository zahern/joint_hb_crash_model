"""Searched-level placebo arm: the shared engine behind the R = 25 / R = 500 runners.

Same generation rule as the fixed-effect arm, but the hard-braking
specification is the searched 11-variable random-parameter model (IC and
RSDSDL5 independent, PA_COM1 / RSDSO correlated) refitted with
``searched_draws`` Laplace draws.  The dispersion is either profiled on the
placebo (``--dispersion profile``, the original R = 25 run) or pinned at the
real searched estimate (``--dispersion pin``, the scale the table reports).

Usage (normally via the thin runners):
    python placebo_searched.py --draws 25 --dispersion pin --reps 3 \
        --out placebo_searched_r25.csv --ref placebo_searched_ref.json
"""
import argparse
import json
import os
import time

import numpy as np

import placebo_common as pc

COLS = ["n_common", "names", "p_hb", "z_hb", "k", "r", "R2", "rep", "seconds",
        "sum_y", "max_y", "bic", "alpha_fit"]

#: Bands for the two quantities the refit does *not* identify.  On the same
#: data and code the real-pair refit moves by ~8e-3 in k and R2 between
#: independent optimiser starts at R = 25 (and ~1.7e-2 at R = 500, ~3e-2 across
#: basins under another BLAS/JAX build), while n_common, the common names, r,
#: the crash fixed effects and alpha all reproduce.  --check-anchor therefore
#: asserts the reproducible quantities and only bounds k / R2 by that measured
#: spread; the drift is printed next to each so a widening is never silent.
K_ANCHOR_BAND = 3e-2
R2_ANCHOR_BAND = 3e-2


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=25)
    ap.add_argument("--dispersion", choices=["profile", "pin"], default="pin")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=pc.SEED)
    ap.add_argument("--out", default="placebo_searched.csv")
    ap.add_argument("--ref", default=None, help="reference JSON to write/check")
    ap.add_argument("--per-rep-dir", default=None,
                    help="write one CSV per replicate here (the R = 500 workflow)")
    ap.add_argument("--check-anchor", action="store_true",
                    help="reproduce the real-pair row and compare to --ref")
    a = ap.parse_args(argv)

    df = pc.load_frame()
    t0 = time.time()
    m_cr = pc.crash_fit(df, draws_R=5)
    b0, beta = pc.crash_betas(m_cr)
    print(f"crash FE alpha={m_cr['alpha']:.4f} ({time.time()-t0:.0f}s)")

    mu = pc.crash_mu(df, m_cr)
    obs_hb = float(df["nm_total"].sum())

    # the real pair: dispersion profiled, at this draw count
    t = time.time()
    m_real = pc.fit_hb_searched(df, "nm_total", draws_R=a.draws, dispersion="profile")
    ref = pc.proportionality(m_real, m_cr)
    print(f"real pair (R={a.draws}, alpha profiled): alpha={m_real['alpha']:.6f} "
          f"n={ref['n_common']} k={ref['k']:.6f} r={ref['r']:.6f} R2={ref['R2']:.6f} "
          f"({time.time()-t:.0f}s)")
    print(f"  {ref['names']}")

    if a.check_anchor and a.ref and os.path.exists(a.ref):
        stored = json.load(open(a.ref))
        sr = stored.get("ref", stored)
        ok = True
        print("against stored reference row (invariants, then estimator band):")
        ok &= pc.compare("n_common", ref["n_common"], sr["n_common"], tol=0)
        same = ref["names"] == sr["names"]
        print(f"  {'PASS' if same else 'FAIL'}  common terms match")
        ok &= same
        ok &= pc.compare("r", ref["r"], sr["r"], tol=1e-3)
        if stored.get("crash_beta_fe"):
            worst = max(abs(beta[f] - stored["crash_beta_fe"][f])
                        for f in stored["crash_beta_fe"])
            env_ok = worst < 5e-3
            print(f"  {'PASS' if env_ok else 'FAIL'}  crash FE betas "
                  f"(max |diff| = {worst:.2e} vs stored 4-dp values)")
            ok &= env_ok
            if not env_ok:
                print("  crash side does not reproduce: this build lands in a "
                      "different numerical environment, so k / R2 below are "
                      "not comparable with the stored row")
        for key, band in (("k", K_ANCHOR_BAND), ("R2", R2_ANCHOR_BAND)):
            drift = abs(float(ref[key]) - float(sr[key]))
            inside = bool(np.isfinite(drift) and drift <= band)
            ok &= inside
            print(f"  {'PASS' if inside else 'FAIL'}  {key}: rebuilt {ref[key]:.6f}  "
                  f"stored {sr[key]:.6f}  drift {drift:.2e}  band {band:.0e} "
                  f"(refit spread, not an identity)")
        print(f"\nANCHOR {'OK' if ok else 'FAILED'}")
        return 0 if ok else 1

    alpha = pc.ALPHA_PINNED if a.dispersion == "pin" else float(m_real["alpha"])
    print(f"placebo dispersion: {a.dispersion} -> alpha={alpha:.6f}")

    rng = np.random.default_rng(a.seed)
    rows = []
    for rep in range(a.reps):
        t = time.time()
        y = pc.draw_nb2(rng, mu, alpha)
        m = pc.fit_hb_searched(df.assign(**{"__placebo": y}), "__placebo",
                               draws_R=a.draws, dispersion=a.dispersion)
        st = pc.proportionality(m, m_cr)
        row = {"n_common": st["n_common"], "names": st["names"],
               "p_hb": st["p_hb"], "z_hb": st["z_hb"],
               "k": st["k"], "r": st["r"], "R2": st["R2"], "rep": rep,
               "seconds": round(time.time() - t, 1),
               "sum_y": float(y.sum()), "max_y": float(y.max()),
               "bic": float(m["bic"]), "alpha_fit": float(alpha),
               "R": a.draws, "ll": float(m["ll"]),
               "k_params": int(m["k_params"]), "n": int(m["n"]),
               "se_src": m["se_src"]}
        rows.append(row)
        print(f"  rep {rep}: sum_y={y.sum():,.0f} max={y.max():,.0f} "
              f"n={st['n_common']} k={st['k']:.4f} r={st['r']:.4f} "
              f"R2={st['R2']:.4f} ({row['seconds']:.0f}s)", flush=True)
        if a.per_rep_dir:
            os.makedirs(a.per_rep_dir, exist_ok=True)
            pc.write_rows([[row.get(c) for c in COLS]],
                          os.path.join(a.per_rep_dir, f"placebo_rep{rep}.csv"), COLS)

    if a.check_anchor:
        return 0
    pc.write_rows([[r.get(c) for c in COLS] for r in rows], a.out, COLS)
    if a.ref:
        pc.write_json({"ref": {"n_common": ref["n_common"], "names": ref["names"],
                               "k": ref["k"], "r": ref["r"], "R2": ref["R2"]},
                       "R": a.draws, "reps": a.reps, "alpha_gen": alpha,
                       "obs_hb": obs_hb,
                       "crash_beta_fe": {f: round(v, 4) for f, v in beta.items()}},
                      a.ref)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
