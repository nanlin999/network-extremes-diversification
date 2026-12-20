"""First-pass (model-free) tail-diversification coefficients kappa_i(x) = P(E_i > x) / P(S_i > x).

E = W S is computed directly from the 2006-2020 tract smoke record (all 5,479 days) for one routine:
  veraset_week     restricted/W_veraset_week.npz, every day
  veraset_daytype  weekday matrix on Mon-Fri, weekend matrix on Sat-Sun
  lodes            data/W_lodes_<year>.npz for each year's days (2020 uses 2019)
Levels x are tract-specific quantiles of home smoke, x_i(p) = q_{S_i}(p), for daily exceedance probabilities p
(p = 0.01 is about 3.7 days a year). Also fixed levels in ug/m3.

Summaries
  pooled kappa(p) = sum_i pop_i #(E_i > x_i) / sum_i pop_i #(S_i > x_i)  (stable ratio-of-counts form of H1's
                    population-weighted kappa-bar), with a 15-year block bootstrap
  tract kappa_i(p) quantiles and population share with kappa_i > 1 (p >= 0.005 only; counts are small above)
  P2 benchmarks: population mean of sum_j w_ij^alpha (asymptotic-independence limit, alpha = 3.3) and 1
  NEAP for means: across-tract coefficient of variation of mean smoke, S vs E
Outputs from Veraset routines are licence-restricted and go to restricted/; LODES outputs go to out/.
Usage: python code/kappa_firstpass.py {veraset_week|veraset_daytype|lodes}
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
ROUTINE = sys.argv[1]
ALPHA = 3.3
PS = [0.02, 0.01, 0.005, 0.002, 0.001, 0.0005]
FIXED = [10.0, 20.0, 35.0, 55.0, 100.0]
B = 1000
rng = np.random.default_rng(20261214)
t0 = time.time()

S = np.load(ROOT / "data/S.npy")
dates = pd.to_datetime(np.load(ROOT / "data/dates.npy"))
year = dates.year.to_numpy(); uy = np.unique(year)
weekend = dates.day_of_week.to_numpy() >= 5
geoid = np.load(ROOT / "data/geoid.npy"); n = geoid.size
acs = pd.read_parquet(ROOT.parent / "human-fire/data/processed/acs_tract_ca.parquet", columns=["geoid", "total_pop"])
pop = acs.set_index("geoid").total_pop.reindex(geoid).fillna(0).to_numpy().astype(float)

E = np.empty_like(S, dtype=np.float32)
if ROUTINE == "veraset_week":
    W = sp.load_npz(ROOT / "restricted/W_veraset_week.npz").tocsr(); Ws = {"all": W}
    E[:] = W @ S
elif ROUTINE == "veraset_daytype":
    Wd = sp.load_npz(ROOT / "restricted/W_veraset_weekday.npz").tocsr()
    We = sp.load_npz(ROOT / "restricted/W_veraset_weekend.npz").tocsr()
    E[:, ~weekend] = Wd @ S[:, ~weekend]; E[:, weekend] = We @ S[:, weekend]
    W = (5 / 7) * Wd + (2 / 7) * We
elif ROUTINE == "lodes":
    for y in uy:
        Wy = sp.load_npz(ROOT / f"data/W_lodes_{min(y, 2019)}.npz").tocsr()
        E[:, year == y] = Wy @ S[:, year == y]
    W = sp.load_npz(ROOT / "data/W_lodes_2019.npz").tocsr()
else:
    raise SystemExit("unknown routine")
t_mat = time.time() - t0

Y = (year[None, :] == uy[:, None]).astype(np.int32)          # 15 x T
out = {"routine": ROUTINE, "alpha_for_bounds": ALPHA, "n_days": int(S.shape[1])}


def counts(level):
    """Per-tract, per-year exceedance counts of E and S above level (n-vector or scalar)."""
    lv = np.asarray(level, dtype=np.float32).reshape(-1, 1) if np.ndim(level) else np.float32(level)
    return (E > lv).astype(np.int32) @ Y.T, (S > lv).astype(np.int32) @ Y.T   # n x 15 each


def pooled(cE, cS, w=pop):
    est = (w @ cE.sum(1)) / (w @ cS.sum(1))
    bs = []
    for _ in range(B):
        k = rng.integers(0, uy.size, uy.size)
        bs.append((w @ cE[:, k].sum(1)) / max(w @ cS[:, k].sum(1), 1e-12))
    return round(float(est), 4), [round(float(v), 4) for v in np.quantile(bs, [.025, .975])]


res = {}
for p in PS:
    x = np.quantile(S, 1 - p, axis=1)
    cE, cS = counts(x)
    est, ci = pooled(cE, cS)
    rec = {"pooled_kappa": est, "boot95": ci, "median_level_ugm3": round(float(np.median(x)), 1),
           "days_per_tract_per_year_S": round(float(cS.sum(1).mean() / uy.size), 2)}
    if p >= 0.005:
        ki = cE.sum(1) / np.maximum(cS.sum(1), 1)
        rec["tract_kappa_p10_p50_p90"] = [round(float(v), 3) for v in np.quantile(ki, [.1, .5, .9])]
        rec["pop_share_kappa_gt1"] = round(float(pop @ (ki > 1) / pop.sum()), 4)
        rec["pop_share_kappa_gt1.2"] = round(float(pop @ (ki > 1.2) / pop.sum()), 4)
        bsh = []
        for _ in range(300):
            k = rng.integers(0, uy.size, uy.size)
            kb = cE[:, k].sum(1) / np.maximum(cS[:, k].sum(1), 1)
            bsh.append(pop @ (kb > 1) / pop.sum())
        rec["pop_share_kappa_gt1_boot95"] = [round(float(v), 4) for v in np.quantile(bsh, [.025, .975])]
    res[f"p={p}"] = rec
out["quantile_levels"] = res

fx = {}
for lv in FIXED:
    cE, cS = counts(lv)
    keep = cS.sum(1) > 0
    est, ci = pooled(cE[keep], cS[keep], pop[keep])
    fx[f"{lv:g}ugm3"] = {"pooled_kappa": est, "boot95": ci, "tracts_with_any_S_exceedance": int(keep.sum())}
out["fixed_levels"] = fx

d = W.diagonal()
Wa = W.copy(); Wa.data = Wa.data ** ALPHA
lb = np.asarray(Wa.sum(1)).ravel()
out["P2_benchmarks"] = {"pop_mean_sum_w_alpha_AI_limit": round(float(pop @ lb / pop.sum()), 4),
                        "complete_dependence_limit": 1.0,
                        "pop_mean_home_share": round(float(pop @ d / pop.sum()), 4)}
mS, mE = S.mean(1), E.mean(1)
out["NEAP_means"] = {"cv_tract_mean_S": round(float(mS.std() / mS.mean()), 4),
                     "cv_tract_mean_E": round(float(mE.std() / mE.mean()), 4),
                     "ratio_mean_E_over_S_top_decile_tracts": round(float(mE[mS >= np.quantile(mS, .9)].sum() / mS[mS >= np.quantile(mS, .9)].sum()), 4),
                     "ratio_mean_E_over_S_bottom_decile_tracts": round(float(mE[mS <= np.quantile(mS, .1)].sum() / mS[mS <= np.quantile(mS, .1)].sum()), 4)}
out["seconds_matmul"] = round(t_mat, 1); out["seconds"] = round(time.time() - t0, 1)
dest = ROOT / ("restricted" if ROUTINE.startswith("veraset") else "out") / f"kappa_firstpass_{ROUTINE}.json"
json.dump(out, open(dest, "w"), indent=1)
np.save(ROOT / ("restricted" if ROUTINE.startswith("veraset") else "out") / f"kappa_tract_p01_{ROUTINE}.npy",
        (lambda c: c[0].sum(1) / np.maximum(c[1].sum(1), 1))(counts(np.quantile(S, 0.99, axis=1))))
print(json.dumps(out, indent=1))
