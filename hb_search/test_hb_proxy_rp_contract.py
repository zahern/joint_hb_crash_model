"""Run with: python -m hb_search.test_hb_proxy_rp_contract

Contract checks for Model C preparation and the real MetaCountRegressor NB2
random-parameter path. The RP tests build and fit fixed, independent-RP and
correlated-RP specs with the installed MCR package; they are not mock tests.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Import JAX before numpy/pandas/MCR on Windows (DLL load order).
import jax  # noqa: F401,E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _metacount_source import activate  # noqa: E402

activate()

from metacountregressor.main_hpc_lc_patch import (  # noqa: E402
    build_model_from_manual_spec,
    build_param_index,
)
from run_rp_check import (  # noqa: E402
    HB_RDM,
    HB_RDM_COR,
    CRASH_FEATS,
    CR_RDM,
    CR_RDM_COR,
)
from nearmiss_hb_analysis import fit_model, _rebuild_mu  # noqa: E402
from hb_search.hb_proxy_terms import (  # noqa: E402
    CRASH_EXPOSURE,
    HB_FEATURE,
    crash_proxy_features,
)
from hb_search.prepare_proxy_validation_input import prepare  # noqa: E402
from hb_search.proxy_validation import validate_model_c  # noqa: E402


def _synthetic_frame(n=160, seed=7):
    rng = np.random.default_rng(seed)
    length = rng.uniform(0.05, 0.5, n)
    aadt = rng.normal(0.0, 1.0, n)
    sl = rng.normal(0.0, 1.0, n)
    mu = length * np.exp(0.2 + 0.4 * aadt + 0.2 * sl)
    y = rng.negative_binomial(1.0, 1.0 / (1.0 + mu))
    df = pd.DataFrame({
        "AADT": aadt,
        "SL": sl,
        "ObsCrashes": y,
        "log_len": np.log(length),
    })
    for col in sorted(set(CRASH_FEATS) |
                      {"IC", "IV_M", "PA_COM1", "RSDSO", "RSDSDL5"}):
        if col not in df:
            df[col] = rng.normal(0.0, 1.0, n)
    return df


def _manual_spec(fixed_terms, rdm_terms, rdm_cor_terms):
    return {
        "fixed_terms": list(fixed_terms),
        "rdm_terms": list(rdm_terms),
        "rdm_cor_terms": list(rdm_cor_terms),
        "grouped_terms": [],
        "hetro_in_means": [],
        "transformations": ["no"] * len(fixed_terms),
        "dispersion": 1,
        "latent_classes": 1,
    }


def _assert_cholesky_pd(fit, n_cor):
    pi = fit["_pi"]
    start, end = pi["chol"]
    assert end - start == n_cor * (n_cor + 1) // 2
    L = np.zeros((n_cor, n_cor))
    idx = start
    for i in range(n_cor):
        for j in range(i + 1):
            raw = fit["params"][idx]
            L[i, j] = np.exp(np.clip(raw, -12.0, 6.0)) if i == j else raw
            idx += 1
    assert np.isfinite(L).all()
    assert np.all(np.linalg.eigvalsh(L @ L.T) > 0.0)


def _assert_finite_fit(fit, frame):
    assert fit["converged"] is True
    assert np.isfinite(fit["ll"])
    assert np.isfinite(fit["se"]).all()
    mu, alpha = _rebuild_mu(frame, fit)
    assert np.isfinite(mu).all() and np.all(mu > 0.0)
    assert np.isfinite(alpha) and alpha > 0.0


def test_existing_telematics_preparation():
    raw = pd.DataFrame({
        "segment_id": [1, 2, 3],
        "ObsCrashes": [0, 1, 2],
        "seg_len_km": [0.5, 0.5, 0.5],
        "lga": [np.nan, "A", "A"],
        "AADT": [100.0, 200.0, 300.0],
        "HB_Total": [0.0, 0.0, 4.0],
        "hb_candidate": [0.0, 0.0, 4.0],
        "hb_critical": [0.0, 0.0, 0.0],
        "hb_extreme": [0.0, 0.0, 0.0],
    })
    out, summary = prepare(raw, geometry=["AADT"])
    assert summary["missing_coverage_rows"] == 1
    assert out["telematics_coverage"].tolist() == [0, 1, 1]
    assert np.isnan(out.loc[0, HB_FEATURE])
    assert out.loc[1, HB_FEATURE] == 0.0
    assert np.isclose(out.loc[2, HB_FEATURE], np.log1p(4.0 / 0.5))
    assert np.allclose(out[CRASH_EXPOSURE], [0.5, 0.5, 0.5])
    assert crash_proxy_features(["AADT"]) == ["AADT", HB_FEATURE]
    assert HB_FEATURE == "log1p_hb_per_km"


def test_mcr_rp_spec_build_and_fit():
    df = _synthetic_frame(n=160, seed=7)
    df["_id"] = np.arange(len(df))
    df["_off"] = df["log_len"]
    data, spec = build_model_from_manual_spec(
        df, _manual_spec(["AADT", "SL"], HB_RDM, HB_RDM_COR),
        id_col="_id", y_col="ObsCrashes", offset_col="_off", R=8,
    )
    assert data is not None
    pi = build_param_index(spec)
    assert spec.model == "nb"
    assert spec.latent_classes == 1
    assert not bool(getattr(spec, "zero_inflated", False))
    assert int(getattr(spec, "Kzi", 0)) == 0
    assert pi["ind_mean"][1] - pi["ind_mean"][0] == len(HB_RDM)
    assert pi["ind_sd"][1] - pi["ind_sd"][0] == len(HB_RDM)
    assert pi["cor_mean"][1] - pi["cor_mean"][0] == len(HB_RDM_COR)
    assert pi["chol"][1] - pi["chol"][0] == len(HB_RDM_COR) * (
        len(HB_RDM_COR) + 1) // 2

    features = ["AADT", "IC", "PA_COM1", "SL"]
    fixed = fit_model(
        df, features, "ObsCrashes", "log_len",
        label="contract-fixed", draws_R=8,
    )
    rp = fit_model(
        df, features, "ObsCrashes", "log_len",
        label="contract-rp", rdm_terms=["IC:normal"],
        rdm_cor_terms=["PA_COM1:normal"], draws_R=8,
    )
    _assert_finite_fit(fixed, df)
    _assert_finite_fit(rp, df)
    assert fixed["n"] == rp["n"] == len(df)
    assert rp["k"] > fixed["k"]
    names = rp["coef_table"]["Variable"].astype(str)
    assert names.str.startswith("RND sd(").any()
    assert names.str.startswith("RND mean(").any()

    crash_manual = _manual_spec(["AADT"], CR_RDM, CR_RDM_COR)
    _, crash_spec = build_model_from_manual_spec(
        df, crash_manual, id_col="_id", y_col="ObsCrashes",
        offset_col="_off", R=8,
    )
    cpi = build_param_index(crash_spec)
    assert cpi["ind_sd"][1] - cpi["ind_sd"][0] == len(CR_RDM)
    assert cpi["cor_mean"][1] - cpi["cor_mean"][0] == len(CR_RDM_COR)

    # Full production-role crash NB2 specification on a small synthetic cohort.
    cr_df = _synthetic_frame(n=120, seed=7)
    cr_fixed = fit_model(
        cr_df, CRASH_FEATS, "ObsCrashes", "log_len",
        label="contract-crash-fixed", draws_R=4,
    )
    cr_rp = fit_model(
        cr_df, CRASH_FEATS, "ObsCrashes", "log_len",
        label="contract-crash-rp", rdm_terms=CR_RDM,
        rdm_cor_terms=CR_RDM_COR, draws_R=4,
    )
    _assert_finite_fit(cr_fixed, cr_df)
    _assert_finite_fit(cr_rp, cr_df)
    assert cr_rp["k"] > cr_fixed["k"]
    _assert_cholesky_pd(cr_rp, len(CR_RDM_COR))
    cr_names = cr_rp["coef_table"]["Variable"].astype(str)
    assert cr_names.str.startswith("RND sd(").sum() == len(CR_RDM)
    assert cr_names.str.startswith("RND mean(").sum() == (
        len(CR_RDM) + len(CR_RDM_COR))


def test_model_c_runs_through_heldout_validator():
    rng = np.random.default_rng(17)
    n = 90
    length = rng.uniform(0.1, 1.0, n)
    aadt = rng.normal(0.0, 1.0, n)
    hb = rng.poisson(20 * length).astype(float)
    mu = length * np.exp(0.5 + 0.4 * aadt + 0.3 * np.log1p(hb / length))
    y = rng.negative_binomial(1.0, 1.0 / (1.0 + mu))
    raw = pd.DataFrame({
        "segment_id": np.arange(n),
        "ObsCrashes": y,
        "seg_len_km": length,
        "lga": "LGA1",
        "AADT": aadt,
        "HB_Total": hb,
        "hb_candidate": hb,
        "hb_critical": np.zeros(n),
        "hb_extreme": np.zeros(n),
    })
    raw.loc[0, ["lga", "HB_Total", "hb_candidate"]] = [np.nan, 0.0, 0.0]
    raw.loc[1, ["HB_Total", "hb_candidate"]] = [0.0, 0.0]
    prepared, _ = prepare(raw, geometry=["AADT"])
    features = crash_proxy_features(["AADT"])
    assert features == ["AADT", HB_FEATURE]
    pred, folds, meta = validate_model_c(
        prepared, ["AADT"], "ObsCrashes", [], "segment_id", 3, 42,
    )
    assert set(pred["model"]) == {"M1_geometry", "M2_observed_HB"}
    assert meta["rows_after_complete_case"] == n - 1
    assert len(pred) == 2 * (n - 1)
    assert str(0) not in set(pred["segment_id"].astype(str))
    assert str(1) in set(pred["segment_id"].astype(str))
    assert np.isfinite(pred["log_score"]).all()
    assert pred.groupby(["model", "segment_id"]).size().eq(1).all()
    assert np.isfinite(folds["mean_delta_log_score"]).all()
    assert meta["identical_rows_all_models"] is True
    assert meta["offset_col"] == CRASH_EXPOSURE
    assert np.isfinite(
        folds.loc[folds.model == "M2_observed_HB", "gamma"]).all()
    assert folds.loc[folds.model == "M1_geometry", "gamma"].isna().all()


if __name__ == "__main__":
    test_existing_telematics_preparation()
    test_mcr_rp_spec_build_and_fit()
    test_model_c_runs_through_heldout_validator()
    print("HB proxy / RP contract checks passed")
