#!/usr/bin/env python3
"""
Held-out prediction + transferability for the HB / crash / joint models.
========================================================================
Adds the validation layer the paper was missing: every selected specification
gets genuine out-of-sample prediction, not just in-sample BIC.

  kfold_oos          random K-fold OOS (log-lik, RMSE, MAE, Pearson, Spearman)
  spatial_transfer   leave-one-LGA-out geographic transfer
  temporal_transfer  train early months -> predict later months (HB panel)
  cross_response     HB spec -> crash response and vice-versa, OOS

Leakage-safe K-fold (issue #2): folds are assigned by `segment_id`
(`hb_search/folds.py`), so the split is reproducible from (seed, k) and can be
written out. Feature selection (`select_fn`) and feature scaling
(`standardize_fold`) use the training rows of each fold only.

Design note on correctness
--------------------------
`fit_nb_model` (in hb_vs_crash_prediction_search.py) fits an NB2 model whose
last parameter is ln(overdispersion). We reconstruct predictions as
    mu_i = exp( beta0 + x_std_i . beta + offset_i )
using the TRAIN-fold scaler, and score them with an independent NB2
log-likelihood. `self_check()` asserts this reconstruction reproduces the
fitted in-sample log-likelihood to numerical tolerance, so the parameterisation
is verified before any OOS number is reported.
"""
import hashlib

import numpy as np
import pandas as pd
from scipy.special import gammaln
import scipy.stats as sps

try:  # imported as part of the hb_search package
    from . import folds as F
    from . import provenance as PV
except ImportError:  # imported flat with hb_search/ on sys.path
    import folds as F
    import provenance as PV

# `fit_nb_model` is resolved on first use, so importing this module (and
# stubbing the fitter in the tests) does not need sklearn / MCR / JAX.
# Tests may set `validation.fit_nb_model` directly to a stub.
fit_nb_model = None


def _import_fitter():
    try:
        from .hb_vs_crash_prediction_search import fit_nb_model as _f
    except ImportError:
        from hb_vs_crash_prediction_search import fit_nb_model as _f
    return _f


def _call_fit(*args, **kwargs):
    global fit_nb_model
    if fit_nb_model is None:
        fit_nb_model = _import_fitter()
    return fit_nb_model(*args, **kwargs)


# --------------------------------------------------------------------------
def _nb2_loglik(y, mu, alpha):
    """NB2 log-likelihood, summed. Var = mu + alpha*mu^2."""
    y = np.asarray(y, float)
    mu = np.clip(np.asarray(mu, float), 1e-10, None)
    if alpha is None or not np.isfinite(alpha) or alpha <= 1e-10:
        # Poisson limit
        return float(np.sum(y * np.log(mu) - mu - gammaln(y + 1)))
    r = 1.0 / alpha
    return float(np.sum(
        gammaln(y + r) - gammaln(r) - gammaln(y + 1)
        + r * np.log(r / (r + mu))
        + y * np.log(mu / (r + mu))
    ))


def predict_mean(fit, df_test, offset_col="log_len"):
    """Reconstruct mu for held-out rows using the train-fold scaler+params."""
    feats = fit["features"]
    params = np.asarray(fit["params"], float)
    scaler = fit["scaler"]
    k = len(feats)
    beta0 = params[0]
    beta = params[1:1 + k]
    Xs = scaler.transform(df_test[feats].values.astype(float))
    off = df_test[offset_col].values.astype(float)
    eta = beta0 + Xs @ beta + off
    return np.exp(np.clip(eta, -30, 30))


def _softplus(x):
    # log(1+exp(x)), overflow-safe
    return float(np.logaddexp(0.0, x))


def _alpha_of(fit):
    """MCR's NB2 dispersion is softplus(raw_param), not exp(raw_param).
    The raw dispersion parameter is the last entry of fit['params'] when the
    coef table's last row is the 'ln(overdispersion)' term."""
    ct = fit.get("coef_table")
    params = np.asarray(fit["params"], float)
    if ct is not None and len(ct) and str(ct["Variable"].iloc[-1]).startswith("ln("):
        return _softplus(params[-1])
    return None  # Poisson limit


def oos_metrics(fit, df_test, y_col, offset_col="log_len"):
    y = df_test[y_col].values.astype(float)
    mu = predict_mean(fit, df_test, offset_col)
    alpha = _alpha_of(fit)
    n = len(y)
    ll = _nb2_loglik(y, mu, alpha)
    resid = y - mu
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    mae = float(np.mean(np.abs(resid)))
    # log-scale RMSE: robust to the heavy right tail of year-aggregated counts,
    # where a few very high-volume segments otherwise dominate raw-count RMSE.
    rmse_log = float(np.sqrt(np.mean((np.log1p(y) - np.log1p(mu)) ** 2)))
    pear = float(np.corrcoef(y, mu)[0, 1]) if np.std(mu) > 0 else np.nan
    spear = float(sps.spearmanr(y, mu).correlation) if np.std(mu) > 0 else np.nan
    return {"n": n, "oos_ll": ll, "oos_ll_per_obs": ll / max(n, 1),
            "rmse": rmse, "rmse_log": rmse_log, "mae": mae,
            "pearson": pear, "spearman": spear}


def self_check(df, features, y_col, offset_col="log_len", tol=1e-3):
    """Verify predict_mean + _nb2_loglik reproduces the fitted in-sample LL."""
    fit = _call_fit(df, features, y_col, offset_col, label="selfcheck")
    mu = predict_mean(fit, df, offset_col)
    ll_recon = _nb2_loglik(df[y_col].values, mu, _alpha_of(fit))
    ok = abs(ll_recon - fit["ll"]) <= tol * max(1.0, abs(fit["ll"]))
    print(f"  [self_check] fitted LL={fit['ll']:.3f}  reconstructed LL="
          f"{ll_recon:.3f}  match={ok}")
    return ok, fit["ll"], ll_recon


# --------------------------------------------------------------------------
def _ids_digest(ids):
    """Short, order-independent digest of a set of segment IDs."""
    h = hashlib.sha256()
    for s in sorted(map(str, ids)):
        h.update(s.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:16]


def split_table(df, features, y_col, offset_col="log_len", k=5, seed=42):
    """Usable rows and their fold labels, assigned by segment_id.

    Uses hb_search/folds.assign_folds, so the split is reproducible from
    (seed, k) and a segment is never in two folds. Raises FoldError if the
    frame has no segment_id or a segment appears on more than one row.
    """
    if "segment_id" not in df.columns:
        raise F.FoldError(
            "K-fold design needs a 'segment_id' column so the split can be "
            "assigned and audited by segment")
    need = list(features) + [y_col, offset_col]
    dfx = df.dropna(subset=need).reset_index(drop=True)
    dfx.attrs = dict(getattr(df, "attrs", {}))
    if dfx["segment_id"].duplicated().any():
        raise F.FoldError(
            "K-fold design: segment_id is not unique in the usable rows")
    fold_tbl = F.assign_folds(dfx[["segment_id"]], k=k, seed=seed)
    return dfx, fold_tbl


def standardize_fold(tr, te, features):
    """Standardise features with TRAIN-fold moments only.

    Returns (tr_std, te_std, mu, sd). The held-out rows never contribute to
    mu or sd; a column with zero training spread gets sd = 1 so it stays
    finite. Row metadata (including the provenance stamp) is preserved.
    """
    mu = tr[features].astype(float).mean()
    sd = tr[features].astype(float).std(ddof=0)
    sd = sd.where(sd > 0, 1.0)
    tr_s = tr.copy()
    te_s = te.copy()
    tr_s[features] = (tr[features].astype(float) - mu) / sd
    te_s[features] = (te[features].astype(float) - mu) / sd
    return tr_s, te_s, mu, sd


def de_selector(candidates, maxiter=60, popsize=15, seed=42, label="DE"):
    """Return a select_fn(tr, y_col, offset_col) for kfold_oos.

    The returned callable runs the differential-evolution feature search on
    whatever frame it is given. kfold_oos passes the training fold only, so the
    search never sees the held-out rows.
    """
    def _select(tr, y_col, offset_col):
        try:
            from . import hb_vs_crash_prediction_search as P
        except ImportError:
            import hb_vs_crash_prediction_search as P
        _, chosen, _ = P.de_feature_search(
            tr, list(candidates), y_col, offset_col,
            label=f"{label}-trainfold", maxiter=maxiter, popsize=popsize,
            seed=seed)
        if not chosen:
            raise ValueError(f"{label}: fold-internal search selected no features")
        return list(chosen)
    return _select


def kfold_oos(df, features, y_col, offset_col="log_len", k=5, seed=42,
              label="", select_fn=None):
    """Random K-fold out-of-sample prediction with leakage-safe folds.

    Folds are assigned by segment_id through hb_search/folds.py. Inside each
    fold:
      * feature selection, when `select_fn` is given, runs on the training
        rows only: select_fn(tr, y_col, offset_col) -> feature names;
      * feature scaling uses the training-fold mean and SD only
        (standardize_fold), and the test rows are transformed with them.
    `features` is the fixed specification when select_fn is None, or the
    candidate pool (used to decide which rows are complete) when select_fn is
    given. Per-fold rows record the fold seed, the digest of the test segment
    IDs, and the selected features when a selector is used.
    """
    dfx, fold_tbl = split_table(df, features, y_col, offset_col, k=k, seed=seed)
    rows = []
    for f in range(k):
        tr_ids, te_ids = F.split(fold_tbl, f)
        tr = dfx[dfx["segment_id"].isin(tr_ids)].copy()
        te = dfx[dfx["segment_id"].isin(te_ids)].copy()
        if len(te) < 5 or len(tr) < 50:
            continue
        if select_fn is not None:
            chosen = [str(c) for c in select_fn(tr, y_col, offset_col)]
            if not chosen:
                raise ValueError(f"[{label}] fold {f}: selector returned no features")
        else:
            chosen = list(features)
        tr_s, te_s, _, _ = standardize_fold(tr, te, chosen)
        fit = _call_fit(tr_s, chosen, y_col, offset_col, label=f"{label}-f{f}")
        m = oos_metrics(fit, te_s, y_col, offset_col)
        m["fold"] = f
        m.update(PV.fit_provenance_cols(fit))
        m["n_train_rows"] = len(tr)
        m["n_test_rows"] = len(te)
        m["n_features"] = len(chosen)
        m["fold_seed"] = seed
        m["fold_test_ids_sha256"] = _ids_digest(te_ids)
        if select_fn is not None:
            m["selected_features"] = ";".join(chosen)
        rows.append(m)
        print(f"  [{label}] fold {f}: OOS LL/obs={m['oos_ll_per_obs']:.4f} "
              f"RMSE={m['rmse']:.3f} MAE={m['mae']:.3f} "
              f"r={m['pearson']:.3f} rho={m['spearman']:.3f}")
    res = pd.DataFrame(rows)
    # Every segment is held out exactly once and trains in the other k-1 folds,
    # so both design totals equal the usable table. Stated explicitly so this
    # row cannot be read as sharing the LGA design's (smaller) tested sample.
    agg = {"k": k, "n": int(res["n"].sum()),
           "oos_ll_per_obs": float(res["oos_ll_per_obs"].mean()),
           "rmse": float(res["rmse"].mean()),
           "rmse_log": float(res["rmse_log"].mean()),
           "mae": float(res["mae"].mean()),
           "pearson": float(res["pearson"].mean()),
           "spearman": float(res["spearman"].mean()),
           "pearson_sd": float(res["pearson"].std()),
           "fold_seed": seed,
           "design_n_tested": int(res["n"].sum()),
           "design_n_trained": int(len(dfx)),
           "design_n_untested": 0}
    return agg, res


def spatial_design_sizes(dfx, region_col="lga"):
    """What a leave-one-region-out design actually covers.

    `groupby(region_col)` drops a missing label, so a segment without a region
    is never a test fold. `dfx[region_col] != reg` keeps it (NaN != reg is
    True), so the same segment sits in every training fold. The design is
    therefore trained on more rows than it ever holds out, and the gap is not
    visible from the per-fold `n` column alone.
    """
    labelled = dfx[region_col].notna()
    return {"design_n_trained": int(len(dfx)),
            "design_n_tested": int(labelled.sum()),
            "design_n_untested": int((~labelled).sum())}


def spatial_agg(rows):
    """Summary of a leave-one-region-out table, e.g. rebuilt from its CSV."""
    if rows is None or len(rows) == 0:
        return None
    first = rows.iloc[0]
    agg = {"n_regions": int(rows["region"].nunique()),
           "regions_beating_baseline": int((rows["delta_ll_vs_base"] > 0).sum()),
           "mean_oos_ll_per_obs": float(rows["oos_ll_per_obs"].mean()),
           "mean_spearman": float(rows["spearman"].mean()),
           "mean_delta_ll_vs_base": float(rows["delta_ll_vs_base"].mean())}
    for key in ("design_n_trained", "design_n_tested", "design_n_untested"):
        if key in rows.columns and pd.notna(first[key]):
            agg[key] = int(first[key])
    return agg


def spatial_transfer(df, features, y_col, offset_col="log_len",
                     region_col="lga", min_test=30, label=""):
    """Leave-one-region-out geographic transfer."""
    dfx = df.dropna(subset=features + [y_col, offset_col]).reset_index(drop=True)
    if region_col not in dfx.columns:
        print(f"  [spatial] region column '{region_col}' absent — skipped")
        return None, None
    sizes = spatial_design_sizes(dfx, region_col)
    print(f"  [{label}] design: {sizes['design_n_tested']:,} of "
          f"{sizes['design_n_trained']:,} segments are held out at least "
          f"once; {sizes['design_n_untested']:,} carry no '{region_col}' "
          f"and are trained on but never tested")
    rows = []
    for reg, te in dfx.groupby(region_col):
        tr = dfx[dfx[region_col] != reg]
        if len(te) < min_test or len(tr) < 100:
            continue
        fit = _call_fit(tr, features, y_col, offset_col, label=f"{label}-{reg}")
        m = oos_metrics(fit, te, y_col, offset_col)
        # baseline: intercept-only predicting held-out region's mean via train mean
        base_mu = np.full(len(te), max(tr[y_col].mean(), 1e-6))
        m["baseline_ll"] = _nb2_loglik(te[y_col].values, base_mu, _alpha_of(fit))
        m["delta_ll_vs_base"] = m["oos_ll"] - m["baseline_ll"]
        m["region"] = str(reg)
        m.update(PV.fit_provenance_cols(fit))
        # per-fold counts next to the design totals: this fold trained on
        # `n_train_rows`, of which `n_train_unlabelled` were never testable
        m["n_train_rows"] = len(tr)
        m["n_train_unlabelled"] = int(tr[region_col].isna().sum())
        m.update(sizes)
        rows.append(m)
        print(f"  [{label}] LGA {reg}: OOS LL/obs={m['oos_ll_per_obs']:.4f} "
              f"dLL_vs_base={m['delta_ll_vs_base']:+.1f} rho={m['spearman']:.3f}")
    if not rows:
        return None, None
    res = pd.DataFrame(rows)
    won = int((res["delta_ll_vs_base"] > 0).sum())
    agg = {"n_regions": len(res), "regions_beating_baseline": won,
           "mean_oos_ll_per_obs": float(res["oos_ll_per_obs"].mean()),
           "mean_spearman": float(res["spearman"].mean()),
           "mean_delta_ll_vs_base": float(res["delta_ll_vs_base"].mean()),
           **sizes}
    return agg, res


def temporal_transfer(df, panel, features, offset_col="log_len",
                      split_frac=0.6, label="HB"):
    """Train an HB-count model on EARLY months, predict LATE months.

    panel: long dataframe [segment_id, ym, hb_count]. We form per-segment
    early- and late-period counts, put them on the modelling table, and use a
    log-exposure offset (log number of months x segment length) so the two
    horizons are comparable.
    """
    if panel is None or "ym" not in panel.columns:
        print("  [temporal] no panel — skipped")
        return None
    months = sorted(panel["ym"].unique())
    if len(months) < 4:
        print(f"  [temporal] only {len(months)} months — skipped")
        return None
    cut = int(len(months) * split_frac)
    early, late = months[:cut], months[cut:]
    def _seg_counts(ms):
        s = (panel[panel["ym"].isin(ms)]
             .groupby("segment_id")["hb_count"].sum())
        return s
    e_cnt, l_cnt = _seg_counts(early), _seg_counts(late)
    base = df[["segment_id"] + features + [offset_col]].copy()
    base["segment_id"] = base["segment_id"].astype(str).str.strip()
    base["y_early"] = base["segment_id"].map(e_cnt).fillna(0).astype(int)
    base["y_late"] = base["segment_id"].map(l_cnt).fillna(0).astype(int)
    base["off_early"] = base[offset_col] + np.log(len(early))
    base["off_late"] = base[offset_col] + np.log(len(late))
    fit = _call_fit(base, features, "y_early", "off_early", label=f"{label}-early")
    m = oos_metrics(fit, base, "y_late", "off_late")
    print(f"  [temporal {label}] train {early[0]}..{early[-1]} -> "
          f"test {late[0]}..{late[-1]}: r={m['pearson']:.3f} "
          f"rho={m['spearman']:.3f} RMSE={m['rmse']:.3f}")
    m.update({"train_months": f"{early[0]}..{early[-1]}",
              "test_months": f"{late[0]}..{late[-1]}",
              "n_train_months": len(early), "n_test_months": len(late)})
    # One fit, one row: carry its frame so this table is as traceable as the
    # fold tables (the frame here is engineered from df, so the used digest
    # differs from the stamp by construction).
    m.update(PV.fit_provenance_cols(fit))
    # Full fingerprint for the artefact receipt: the columns above truncate the
    # digests, and provenance.record needs them whole. The writer pops this
    # key so it never lands in the CSV.
    m["_provenance"] = fit.get("provenance")
    return m
