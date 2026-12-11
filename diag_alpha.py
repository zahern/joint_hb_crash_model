"""Why do the searched-level placebo fits report alpha ~950-1200 when the
generator drew NB2 with alpha = 6.934?

Separates three possibilities:
  (1) the generator is not what we think  -> moment alpha at the TRUE mu, and
      the profile alpha with mu held fixed at the generating value;
  (2) the response is pathological (a handful of extreme cells) -> mu / y tail
      statistics;
  (3) the random-parameter fit inflates alpha through mean misspecification
      -> fixed-effect (no RP) fit on the same placebo draw, compared with the
      real data's fixed-effect alpha (70.54).
"""
import os
import sys
import time

import numpy as np

import jax  # noqa: F401  (must precede scipy/sklearn: jaxlib DLL order)

P = ("//hpc-fs.qut.edu.au/ahernz/test_runs_tours/demand_/paper/"
     "Unofficial_Transportation_Research_Board__TRB__LaTeX_template")
sys.path.insert(0, P)
os.chdir(P)

import pandas as pd
import scipy.special as sp
from scipy.optimize import minimize_scalar
from sklearn.preprocessing import StandardScaler
import nearmiss_hb_analysis as nb

ALPHA = 6.934048399896214
FEATS_HB = list(nb.HB_PAPER_SPEC)
FEATS_CR = pd.read_csv("hb_final_features_crash.csv")["feature"].tolist()


def q(x, p):
    return float(np.quantile(np.asarray(x, float), p))


df, GEO, nm_cols = nb.load_data()
df = df.dropna(subset=FEATS_HB + FEATS_CR +
               ["ObsCrashes", "nm_total", "log_len"]).reset_index(drop=True)
print(f"rows {len(df):,}", flush=True)

t0 = time.time()
m_cr_fe = nb.fit_model(df, FEATS_CR, "ObsCrashes", "log_len",
                       label="crash-ref-fe", draws_R=5)
s, e = m_cr_fe["_pi"]["fixed"]
beta = np.asarray(m_cr_fe["params"])[s:e]
print(f"crash FE refit: alpha={m_cr_fe['alpha']:.4f} ({time.time()-t0:.0f}s)", flush=True)

Z = StandardScaler().fit_transform(df[FEATS_CR].values.astype(float))
eta = beta[0] + Z @ beta[1:]
base = np.exp(eta + df["log_len"].values)
C = float(df["nm_total"].sum()) / base.sum()
mu = C * base

print(f"\n[mu] C={C:.4f}  min={mu.min():.4g}  q50={q(mu,.5):.1f}  q90={q(mu,.9):.1f}  "
      f"q99={q(mu,.99):.1f}  max={mu.max():.4g}")
for n in (1, 10, 50, 100):
    idx = np.argsort(mu)[-n:]
    print(f"     top {n:3d} cells hold {100*mu[idx].sum()/mu.sum():5.1f}% of sum(mu)")
print(f"     mean(mu)={mu.mean():.1f}  E[mu^2]/E[mu]^2={np.mean(mu**2)/mu.mean()**2:.1f}")

# real HB response on the same scale, for reference
y_real = df["nm_total"].values.astype(float)
print(f"[real HB] sum={y_real.sum():,.0f} max={y_real.max():,.0f} "
      f"zeros={100*(y_real == 0).mean():.1f}%  "
      f"top10 share={100*np.sort(y_real)[-10:].sum()/y_real.sum():.1f}%  "
      f"moment alpha at crash-mu="
      f"{(np.sum((y_real - mu)**2 - mu))/np.sum(mu**2):.1f}")


def nb2_nll(loga, y, mu_):
    a = np.exp(loga)
    r = 1.0 / a
    return -np.sum(sp.gammaln(y + r) - sp.gammaln(r) - sp.gammaln(y + 1.0)
                   + r * np.log(r) - r * np.log(r + mu_)
                   + y * (np.log(mu_) - np.log(r + mu_)))


def profile_alpha(y, mu_):
    res = minimize_scalar(lambda la: nb2_nll(la, y, mu_),
                          bounds=(np.log(1e-4), np.log(1e6)), method="bounded",
                          options={"xatol": 1e-6})
    return float(np.exp(res.x)), float(-res.fun)


rng = np.random.default_rng(20261127)
p_nb = 1.0 / (1.0 + ALPHA * mu)
for rep in range(3):
    y = rng.negative_binomial(1.0 / ALPHA, p_nb).astype(float)
    a_true_mu, ll = profile_alpha(y, mu)
    moment = float((np.sum((y - mu) ** 2) - np.sum(mu)) / np.sum(mu ** 2))
    print(f"\n[placebo rep {rep}] sum={y.sum():,.0f} max={y.max():,.0f} "
          f"zeros={100*(y == 0).mean():.1f}%  top10 share="
          f"{100*np.sort(y)[-10:].sum()/y.sum():.1f}%")
    print(f"   generated alpha={ALPHA:.4f}; profile alpha with mu FIXED at the "
          f"generating mean = {a_true_mu:.3f} (ll={ll:,.1f}); moment alpha={moment:.3f}")
    keep = y.copy()
    if rep == 0:
        y0 = keep

# fixed-effect (no random parameters) HB fit on placebo rep 0
t0 = time.time()
m_fe = nb.fit_model(df.assign(__y=y0), FEATS_HB, "__y", "log_len",
                    label="placebo-fe", verbose=False, draws_R=5)
print(f"\n[placebo rep0, FE HB spec] alpha={m_fe['alpha']:.3f} "
      f"BIC={m_fe['bic']:.1f} ({time.time()-t0:.0f}s)")
t0 = time.time()
m_fe_real = nb.fit_model(df, FEATS_HB, "nm_total", "log_len",
                         label="real-fe", verbose=False, draws_R=5)
print(f"[real HB, FE HB spec]      alpha={m_fe_real['alpha']:.3f} "
      f"BIC={m_fe_real['bic']:.1f} ({time.time()-t0:.0f}s)")
print("DONE")
