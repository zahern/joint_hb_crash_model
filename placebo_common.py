"""Shared core for the placebo calibration of the proportionality statistic.

This reconstructs the harnesses that produced ``placebo_fe_runs.csv``,
``placebo_searched_r25.csv`` and ``placebo_searched_r500.csv``.  The originals
lived in ``C:\\Windows\\Temp`` and were lost; the method below is the one
written up in the gap-check note, and the pieces that survive independently are
used as anchors:

* ``diag_alpha.py`` (rescued from temp) fixes the generator exactly:
  standardise the crash features, build ``eta`` from the crash fixed-effect
  fit, ``base = exp(eta + log_len)``, rescale so ``sum(mu)`` equals the
  observed hard-braking total, and draw NB2 with
  ``rng.negative_binomial(1/alpha, 1/(1 + alpha*mu))``.
* ``nearmiss_hb_analysis.mixed_coefficient_proportionality`` is the statistic:
  common terms are the features jointly significant at ``p < 0.10`` in both
  models, ``k = sum(b_hb b_cr) / sum(b_hb^2)``, ``r = corr(b_hb, b_cr)``,
  ``R^2 = 1 - ||b_cr - k b_hb||^2 / ||b_cr||^2``.
* ``placebo_fe_ref.json`` / ``placebo_searched_ref.json`` record the real-pair
  rows, which are deterministic and therefore checkable: a rebuilt harness is
  only faithful if it reproduces them.

Design held fixed across arms: a placebo hard-braking series is generated from
exposure and geometry alone, so the two responses share no behavioural signal;
the hard-braking specification is then refitted to the placebo series and the
statistic recomputed with the rule above.

Searched level: the 11-variable specification with IC and RSDSDL5 independent
random parameters and PA_COM1 / RSDSO correlated (per the gap-check note), and
the dispersion either profiled (``dispersion="profile"``) or pinned at the
real searched estimate (``dispersion="pin"``, alpha = 6.934048399896214, the
scale the table reports).
"""
import json
import os
import sys
import time

import numpy as np

import jax  # noqa: F401  must precede scipy/sklearn (jaxlib DLL load order)

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
os.chdir(HERE)

import pandas as pd
import mcr_provenance as MP
from scipy import stats as sstats
from sklearn.preprocessing import StandardScaler

import nearmiss_hb_analysis as nb

_V = getattr(nb, "_V", lambda f: f)

HB_FEATS = list(nb.HB_PAPER_SPEC)
CRASH_FEATS = pd.read_csv(os.path.join(HERE, "hb_final_features_crash.csv"))["feature"].tolist()

#: pinned dispersion: the real searched hard-braking estimate
ALPHA_PINNED = 6.934048399896214
#: default generator seed (the seed diag_alpha.py used when diagnosing alpha)
SEED = 20261127

#: random-parameter blocks of the searched hard-braking specification
HB_RDM = ["IC:normal", "RSDSDL5:normal"]
HB_RDM_COR = ["PA_COM1:normal", "RSDSO:normal"]


# ----------------------------------------------------------------------
# data
# ----------------------------------------------------------------------
def load_frame():
    """Segment frame, restricted to rows complete on both responses and specs."""
    df, _geo, _nm = nb.load_data()
    df = df.dropna(subset=HB_FEATS + CRASH_FEATS +
                   ["ObsCrashes", "nm_total", "log_len"]).reset_index(drop=True)
    return df


# ----------------------------------------------------------------------
# crash side: the fixed-effect fit that defines the placebo mean
# ----------------------------------------------------------------------
def crash_fit(df, draws_R=5):
    return nb.fit_model(df, CRASH_FEATS, "ObsCrashes", "log_len",
                        label="crash-ref-fe", draws_R=draws_R)


def crash_betas(model):
    """(intercept, {feature: estimate}) from a fixed-effect crash fit."""
    s, e = model["_pi"]["fixed"]
    b = np.asarray(model["params"])[s:e]
    return float(b[0]), {f: float(b[i + 1]) for i, f in enumerate(CRASH_FEATS)}


def crash_mu(df, model, features=None):
    """Placebo mean: C * exp(eta_crash + log_len), rescaled to the HB total.

    ``features`` defaults to the whole crash specification (arm A); passing
    ``["AADT"]`` gives the exposure-only arm B.
    """
    features = list(features or CRASH_FEATS)
    b0, beta = crash_betas(model)
    Z = StandardScaler().fit_transform(df[features].values.astype(float))
    vec = np.array([beta[f] for f in features])
    eta = b0 + Z @ vec
    base = np.exp(eta + df["log_len"].values)
    C = float(df["nm_total"].sum()) / base.sum()
    return C * base


def draw_nb2(rng, mu, alpha):
    """One NB2 draw with mean ``mu`` and dispersion ``alpha`` (as diag_alpha.py)."""
    p = 1.0 / (1.0 + alpha * mu)
    return rng.negative_binomial(1.0 / alpha, p).astype(float)


# ----------------------------------------------------------------------
# hard-braking side: fixed-effect and pinned-dispersion fits
# ----------------------------------------------------------------------
def fit_hb_fe(df, y_col, draws_R=5):
    return nb.fit_model(df, HB_FEATS, y_col, "log_len", label=f"hb-fe-{y_col}",
                        draws_R=draws_R)


def _p_from_z(z):
    return 2 * (1 - sstats.norm.cdf(abs(z))) if np.isfinite(z) else np.nan


def fit_hb_searched(df, y_col, draws_R=500, dispersion="profile"):
    """Fit the searched hard-braking specification to ``y_col``.

    ``dispersion="profile"`` estimates alpha (``nearmiss_hb_analysis.fit_model``).
    ``dispersion="pin"`` holds alpha at :data:`ALPHA_PINNED`, optimises the
    remaining 18 parameters and takes SEs from that free block only, which is
    the parameterisation the R = 500 table reports.
    """
    if dispersion == "profile":
        m = nb.fit_model(df, HB_FEATS, y_col, "log_len",
                         rdm_terms=HB_RDM, rdm_cor_terms=HB_RDM_COR,
                         draws_R=draws_R, label=f"hb-rp-{y_col}")
        m["k_params"] = int(m["_pi"]["total_params"]) - 1  # alpha excluded
        m["se_src"] = "autodiff"
        return m
    if dispersion != "pin":
        raise SystemExit(f"unknown dispersion mode: {dispersion}")
    return _fit_pinned(df, y_col, draws_R=draws_R)


def _fit_pinned(df, y_col, draws_R, alpha=ALPHA_PINNED):
    feats = HB_FEATS
    df_m = df.dropna(subset=feats + [y_col, "log_len"]).reset_index(drop=True)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(df_m[feats].values.astype(float))
    fstd = [f"__f{i}__" for i in range(len(feats))]
    col2f = {f: fstd[i] for i, f in enumerate(feats)}
    for i in range(len(feats)):
        df_m[fstd[i]] = Xs[:, i]

    def _remap(terms):
        out = []
        for t in terms:
            base, sep, dist = t.partition(":")
            std = col2f.get(base, base)
            out.append(f"{std}:{dist}" if sep else std)
        return out

    rdm, rdm_cor = _remap(HB_RDM), _remap(HB_RDM_COR)
    bases = {t.split(":")[0] for t in HB_RDM + HB_RDM_COR}
    active = [f for f in feats if f not in bases]

    manual = {
        "fixed_terms": [col2f[f] for f in active],
        "rdm_terms": rdm, "rdm_cor_terms": rdm_cor,
        "grouped_terms": [], "hetro_in_means": [],
        "transformations": ["no"] * len(active),
        "dispersion": 1, "latent_classes": 1,
    }
    df_m["_id"] = np.arange(len(df_m))
    df_m["_off"] = df_m["log_len"].values.astype(float)
    data, spec = nb.build_model_from_manual_spec(
        df_m, manual, id_col="_id", y_col=y_col, offset_col="_off", R=draws_R)
    spec = nb.replace(spec, model="nb")
    pi = nb.build_param_index(spec)
    K = pi["total_params"]

    dpos = pi["dispersion"]
    dpos = dpos[0] if isinstance(dpos, (tuple, list)) else int(dpos)
    free = [i for i in range(K) if i != dpos]
    yv = df_m[y_col].values.astype(float)

    def _full(pf):
        p = np.zeros(K)
        p[free] = pf
        p[dpos] = np.log(alpha)
        return p

    def obj(pf):
        return float(nb.mixed_model_loglik(nb.jnp.array(_full(pf)), data, spec,
                                           indivi=False))

    p0 = np.zeros(K)
    s, e = pi["fixed"]
    p0[s] = np.log(max(yv.mean(), 0.01))
    pf0 = p0[free]

    rng = np.random.default_rng(12345)
    best_pf, best_obj, best_res = None, np.inf, None
    for attempt in range(3):
        start = pf0.copy() if attempt == 0 else pf0 + rng.normal(0, 0.1, size=len(free))
        res = nb.scipy_min(obj, start, method="L-BFGS-B", options={"maxiter": 5000})
        if res.fun < best_obj:
            best_pf, best_obj, best_res = np.asarray(res.x, float), float(res.fun), res

    full = _full(best_pf)
    se_free = np.asarray(nb._scipy_hessian_se(obj, best_pf), float)
    se_full = np.full(K, np.nan)
    se_full[free] = se_free

    # name every parameter position with the same display labels
    # mixed_coefficient_proportionality looks up in nb.fit_model's table: a
    # random mean must never carry the bare feature label, or the statistic
    # reads it as a fixed effect and keeps it as a common term
    names = ["(Intercept)"] + [_V(f) for f in active]
    if "ind_mean" in pi:
        names += [f"RND mean({_V(t.split(':')[0])})" for t in HB_RDM]
    if "cor_mean" in pi:
        names += [f"RND mean({_V(t.split(':')[0])})" for t in HB_RDM_COR]
    if "ind_sd" in pi:
        names += [f"RND sd({_V(t.split(':')[0])})" for t in HB_RDM]
    if "chol" in pi:
        cvars = [_V(t.split(":")[0]) for t in HB_RDM_COR]
        names += [f"chol({cvars[i]}|{cvars[j]})"
                  for i in range(len(cvars)) for j in range(i + 1)]
    names += [f"param{j}" for j in range(len(names), dpos)]
    names = names[:dpos] + ["alpha"]
    while len(names) < K:
        names.append(f"param{len(names)}")

    est = full.copy()
    z = np.where(se_full > 1e-12, est / se_full, np.nan)
    p = np.array([_p_from_z(v) for v in z])
    p[dpos] = np.nan
    z[dpos] = np.nan
    coef_tbl = pd.DataFrame({"Variable": names, "Estimate": est,
                             "Std.Err": se_full, "z": z, "p": p})

    ll = -best_obj
    k_params = len(free)
    n = len(df_m)
    return {"label": f"hb-pinned-{y_col}", "ll": ll,
            "aic": 2 * k_params - 2 * ll,
            "bic": k_params * np.log(n) - 2 * ll,
            "k": k_params + 1, "n": n, "converged": bool(best_res.success),
            "coef_table": coef_tbl, "params": full, "se": se_full,
            "features": feats, "y_col": y_col, "scaler": scaler,
            "rdm_terms": HB_RDM, "rdm_cor_terms": HB_RDM_COR,
            "_spec": spec, "_pi": pi, "alpha": float(alpha),
            "k_params": k_params, "se_src": "free-block-hessian"}


# ----------------------------------------------------------------------
# the statistic
# ----------------------------------------------------------------------
def proportionality(model_hb, model_crash):
    """mixed_coefficient_proportionality's rule, without writing a figure."""
    feats_hb, feats_cr = model_hb["features"], model_crash["features"]
    th = model_hb["coef_table"].set_index("Variable")
    tc = model_crash["coef_table"].set_index("Variable")
    keep = []
    for f in sorted(set(feats_hb) & set(feats_cr)):
        v = _V(f)
        if v in th.index and v in tc.index:
            ph, pc = th.loc[v, "p"], tc.loc[v, "p"]
            if np.isfinite(ph) and np.isfinite(pc) and ph < 0.10 and pc < 0.10:
                keep.append((f, float(th.loc[v, "Estimate"]), float(tc.loc[v, "Estimate"]),
                             float(ph), float(th.loc[v, "z"])))
    if len(keep) < 2:
        return {"n_common": len(keep), "names": "; ".join(_V(k[0]) for k in keep),
                "k": np.nan, "r": np.nan, "R2": np.nan,
                "p_hb": "; ".join(f"{k[3]:.2g}" for k in keep),
                "z_hb": "; ".join(f"{k[4]:.2g}" for k in keep)}
    b_hb = np.array([k[1] for k in keep])
    b_cr = np.array([k[2] for k in keep])
    k_hat = float(np.sum(b_hb * b_cr) / np.sum(b_hb ** 2))
    resid = b_cr - k_hat * b_hb
    rss = float(np.sum(resid ** 2))
    tss = float(np.sum(b_cr ** 2))
    return {"n_common": len(keep),
            "names": "; ".join(_V(k[0]) for k in keep),
            "k": k_hat,
            "r": float(np.corrcoef(b_hb, b_cr)[0, 1]),
            "R2": 1 - rss / tss if tss > 0 else 0.0,
            "p_hb": "; ".join(f"{k[3]:.2g}" for k in keep),
            "z_hb": "; ".join(f"{k[4]:.2g}" for k in keep)}


# ----------------------------------------------------------------------
# small IO helpers
# ----------------------------------------------------------------------
def write_rows(rows, path, columns):
    df = pd.DataFrame(rows, columns=columns)
    df.to_csv(path, index=False)
    MP.stamp_tex(path, "placebo_common.py")
    print(f"wrote {path} ({len(df)} rows)")
    return df


def write_json(payload, path):
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"wrote {path}")


def compare(label, got, want, tol=1e-6):
    """Print a PASS/FAIL line for a rebuilt value against the stored one."""
    ok = (got is not None and want is not None
          and np.isfinite(got) and np.isfinite(want)
          and abs(float(got) - float(want)) <= tol)
    print(f"  {'PASS' if ok else 'FAIL'}  {label}: rebuilt {got}  stored {want}")
    return ok
