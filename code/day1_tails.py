"""Day-1 checks 1 (tail heaviness), 2 (spatial variation of tails) and 4 (number of events).

Per tract: runs declustering (run length R days) of exceedances above a tract threshold u_i,
taken as a quantile of that tract's positive days; cluster maxima are fitted with a GPD by
maximum likelihood (scipy genpareto, loc fixed at u_i).
Per region (1-degree lon/lat cells): GPD with common xi and tract-specific sigma_i would be the
regional-frequency route; as a quick, dependence-robust check we fit the GPD to pooled declustered
excesses scaled by each tract's mean excess (so xi is common, scale is removed), with a
year-block bootstrap (15 blocks) for the interval, which respects cross-tract dependence.

Output: out/day1_tails_tract.csv, out/day1_tails_region.csv, out/day1_tails.json
"""
import json, time, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import genpareto
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
R = 3                                   # run length for declustering (days)
QS = [0.80, 0.90, 0.95]                 # thresholds: quantiles of a tract's positive days
Q_FIT = 0.90                            # threshold used for the per-tract GPD fits
FIXED = [35.0, 55.0, 100.0]             # fixed levels (ug/m3) for event counts
rng = np.random.default_rng(20261213)
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else None

t0 = time.time()
S = np.load(ROOT / "data/S.npy")
dates = pd.to_datetime(np.load(ROOT / "data/dates.npy"))
year = dates.year.to_numpy()
tr = pd.read_csv(ROOT.parent / "smoke-mobility-sim/inputs/tracts.csv", dtype={"geoid": str})
n = S.shape[0] if LIMIT is None else LIMIT


def decluster(x, u, r=R):
    """Runs declustering: returns (cluster maxima, index of the max) for x > u."""
    exc = np.flatnonzero(x > u)
    if exc.size == 0:
        return np.array([]), np.array([], int)
    breaks = np.flatnonzero(np.diff(exc) > r) + 1
    groups = np.split(exc, breaks)
    idx = np.array([g[np.argmax(x[g])] for g in groups])
    return x[idx], idx


def gpd_nll(par, y):
    xi, ls = par; s = np.exp(ls)
    if abs(xi) < 1e-6:
        return y.size * ls + y.sum() / s
    z = 1 + xi * y / s
    if np.any(z <= 0):
        return 1e10
    return y.size * ls + (1 + 1 / xi) * np.log(z).sum()


def fit_gpd(y, starts=(0.1, 0.4, -0.1)):
    """MLE for GPD on excesses y > 0; returns xi, sigma, se_xi (observed information)."""
    best = None
    for xi0 in starts:
        r = minimize(gpd_nll, [xi0, np.log(y.mean())], args=(y,), method="Nelder-Mead",
                     options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 4000})
        if best is None or r.fun < best.fun:
            best = r
    xi, ls = best.x
    # numerical Hessian for the SE of xi
    h = 1e-4; f = lambda p: gpd_nll(p, y)
    H = np.zeros((2, 2)); p0 = best.x
    for a in range(2):
        for b in range(2):
            ea = np.eye(2)[a] * h; eb = np.eye(2)[b] * h
            H[a, b] = (f(p0 + ea + eb) - f(p0 + ea - eb) - f(p0 - ea + eb) + f(p0 - ea - eb)) / (4 * h * h)
    try:
        se = float(np.sqrt(np.linalg.inv(H)[0, 0]))
    except np.linalg.LinAlgError:
        se = np.nan
    return float(xi), float(np.exp(ls)), se


rows = []
excess_store = {}                       # tract -> (excesses at Q_FIT, years of cluster maxima)
for i in range(n):
    x = S[i]; pos = x[x > 0]
    rec = {"geoid": tr.geoid[i], "n_pos": int(pos.size), "share_pos": pos.size / x.size}
    for q in QS:
        u = np.quantile(pos, q)
        m, idx = decluster(x, u)
        rec[f"u{int(q*100)}"] = float(u)
        rec[f"nexc{int(q*100)}"] = int((x > u).sum())
        rec[f"nclus{int(q*100)}"] = int(m.size)
        if q == Q_FIT:
            y = m - u
            excess_store[i] = (y, year[idx])
            if m.size >= 10:
                xi, sig, se = fit_gpd(y)
            else:
                xi, sig, se = np.nan, np.nan, np.nan
            rec.update(xi=xi, sigma=sig, se_xi=se)
    for lv in FIXED:
        rec[f"nclus_gt{int(lv)}"] = int(decluster(x, lv)[0].size)
    rec["max"] = float(x.max())
    rows.append(rec)
    if i == 199 and LIMIT is None:
        print(f"200 tracts in {time.time()-t0:.1f}s", flush=True)

T = pd.DataFrame(rows).merge(tr[["geoid", "lon", "lat", "county", "pct_wui"]], on="geoid")
T.to_csv(ROOT / "out/day1_tails_tract.csv", index=False)

# ---- regional pooled xi (1-degree cells), scale removed by each tract's mean excess --------------
T["cell"] = (np.floor(T.lon).astype(int)).astype(str) + "_" + (np.floor(T.lat).astype(int)).astype(str)
reg = []
for cell, g in T.groupby("cell"):
    ids = [T.index.get_loc(k) for k in g.index if T.index.get_loc(k) in excess_store]
    ys, yrs = [], []
    for i in ids:
        y, yy = excess_store[i]
        if y.size >= 5:
            ys.append(y / y.mean()); yrs.append(yy)
    if len(ys) == 0:
        continue
    y_all = np.concatenate(ys); yr_all = np.concatenate(yrs)
    xi, _, se = fit_gpd(y_all)
    uy = np.unique(year)
    boots = []
    for b in range(200):
        pick = rng.choice(uy, size=uy.size, replace=True)
        yb = np.concatenate([y_all[yr_all == p] for p in pick])
        if yb.size >= 30:
            boots.append(fit_gpd(yb, starts=(xi,))[0])
    lo, hi = (np.quantile(boots, [0.025, 0.975]) if len(boots) > 50 else (np.nan, np.nan))
    reg.append({"cell": cell, "n_tracts": len(g), "n_clusters_pooled": int(y_all.size),
                "xi": xi, "boot_lo": float(lo), "boot_hi": float(hi),
                "lon": g.lon.mean(), "lat": g.lat.mean(), "pct_wui": g.pct_wui.mean()})
Rg = pd.DataFrame(reg); Rg.to_csv(ROOT / "out/day1_tails_region.csv", index=False)

ok = T.dropna(subset=["xi"])
summ = {
    "declustering_run_length_days": R, "fit_threshold_quantile_of_positive_days": Q_FIT,
    "n_tracts": int(len(T)), "n_tracts_fitted": int(len(ok)),
    "positive_days_per_tract_median": float(T.n_pos.median()),
    "positive_days_per_tract_range": [int(T.n_pos.min()), int(T.n_pos.max())],
    "clusters_per_tract": {f"q{int(q*100)}": {
        "median": float(T[f"nclus{int(q*100)}"].median()),
        "p10": float(T[f"nclus{int(q*100)}"].quantile(.1)),
        "p90": float(T[f"nclus{int(q*100)}"].quantile(.9)),
        "threshold_median_ugm3": float(T[f"u{int(q*100)}"].median())} for q in QS},
    "clusters_per_tract_fixed_level": {f">{int(l)}": {
        "median": float(T[f"nclus_gt{int(l)}"].median()),
        "share_tracts_ge20": float((T[f"nclus_gt{int(l)}"] >= 20).mean())} for l in FIXED},
    "xi_tract": {"median": float(ok.xi.median()), "p10": float(ok.xi.quantile(.1)),
                 "p90": float(ok.xi.quantile(.9)), "share_pos": float((ok.xi > 0).mean()),
                 "share_lower95_gt0": float((ok.xi - 1.96 * ok.se_xi > 0).mean()),
                 "share_upper95_lt0": float((ok.xi + 1.96 * ok.se_xi < 0).mean()),
                 "median_se": float(ok.se_xi.median())},
    "sigma_tract": {"median": float(ok.sigma.median()), "p10": float(ok.sigma.quantile(.1)),
                    "p90": float(ok.sigma.quantile(.9))},
    "xi_region": {"n_cells": int(len(Rg)), "median": float(Rg.xi.median()),
                  "share_pos": float((Rg.xi > 0).mean()),
                  "share_boot_lo_gt0": float((Rg.boot_lo > 0).mean()),
                  "share_boot_hi_lt0": float((Rg.boot_hi < 0).mean())},
    "corr_xi_pctwui_spearman": float(ok[["xi", "pct_wui"]].corr("spearman").iloc[0, 1]),
    "corr_sigma_pctwui_spearman": float(ok[["sigma", "pct_wui"]].corr("spearman").iloc[0, 1]),
    "seconds": round(time.time() - t0, 1),
    "versions": {"numpy": np.__version__, "pandas": pd.__version__,
                 "scipy": __import__("scipy").__version__},
}
json.dump(summ, open(ROOT / "out/day1_tails.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
