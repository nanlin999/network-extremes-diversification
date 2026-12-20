"""Day-1 checks 1-2, pooled: statewide and by-WUI-tercile GPD shape with a year-block bootstrap,
and a public proxy for the P3 tail contrast (neighbours within D km vs own tract).

Pooled xi: per-tract declustered excesses above the tract's 90th percentile of positive days,
each divided by the tract's mean excess (removes scale), pooled; bootstrap resamples the 15 years.
Tail contrast proxy: rate of declustered episodes with S > x (x = 35, 55 ug/m3) per tract, and the
mean rate over other tracts within D km (a stand-in for destinations; no mobility data used).
Output: out/day1_pooled.json, out/day1_contrast_tract.csv
"""
import json, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
import importlib.util

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("t", ROOT / "code/day1_tails.py")
src = open(ROOT / "code/day1_tails.py").read().split("rows = []")[0]
ns = {"__file__": str(ROOT / "code/day1_tails.py"), "__name__": "lib"}
exec(src.replace("LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else None", "LIMIT = None"), ns)
S, year, tr, decluster, fit_gpd = ns["S"], ns["year"], ns["tr"], ns["decluster"], ns["fit_gpd"]
rng = np.random.default_rng(20261214)
t0 = time.time()

ys, yrs, tid = [], [], []
for i in range(S.shape[0]):
    x = S[i]; u = np.quantile(x[x > 0], 0.90)
    m, idx = decluster(x, u)
    if m.size >= 5:
        y = m - u; ys.append(y / y.mean()); yrs.append(year[idx]); tid.append(np.full(m.size, i))
y_all, yr_all, id_all = map(np.concatenate, (ys, yrs, tid))
uy = np.unique(year)


def pooled(mask, B=300):
    y, yr = y_all[mask], yr_all[mask]
    xi = fit_gpd(y)[0]
    bs = []
    for _ in range(B):
        pick = rng.choice(uy, uy.size, replace=True)
        yb = np.concatenate([y[yr == p] for p in pick])
        bs.append(fit_gpd(yb, starts=(xi,))[0])
    # leave-one-year-out, to show which seasons drive xi
    loo = {int(p): round(fit_gpd(y[yr != p], starts=(xi,))[0], 3) for p in uy}
    return {"xi": round(xi, 3), "boot95": [round(v, 3) for v in np.quantile(bs, [.025, .975])],
            "n_excess": int(mask.sum()), "leave_one_year_out": loo}


wui = tr.pct_wui.to_numpy()
terc = (np.digitize(wui, np.quantile(wui[wui > 0], [1 / 3, 2 / 3])) + 1) * (wui > 0)  # 0 = no WUI
out = {"statewide": pooled(np.ones_like(y_all, bool))}
for k, name in enumerate(["no_wui", "wui_low", "wui_mid", "wui_high"]):
    out[f"pooled_{name}"] = pooled(terc[id_all] == k, B=200)

# ---- tail-contrast proxy ----------------------------------------------------------------------
lat0 = np.deg2rad(37.0)
xy = np.c_[tr.lon.to_numpy() * 111.32 * np.cos(lat0), tr.lat.to_numpy() * 110.57]
kd = cKDTree(xy)
C = pd.DataFrame({"geoid": tr.geoid})
for lv in (35.0, 55.0):
    rate = np.array([decluster(S[i], lv)[0].size for i in range(S.shape[0])]) / 15.0
    C[f"rate_gt{int(lv)}"] = rate
    for D in (10, 25, 50):
        nb = kd.query_ball_point(xy, r=D)
        nbr = np.array([rate[[j for j in l if j != i]].mean() if len(l) > 1 else np.nan
                        for i, l in enumerate(nb)])
        C[f"nbr{D}_gt{int(lv)}"] = nbr
        ratio = (nbr + 1 / 15) / (rate + 1 / 15)      # +1 episode per 15 y to avoid 0/0
        out[f"contrast_gt{int(lv)}_D{D}km"] = {
            "share_tracts_nbr_rate_higher": round(float(np.nanmean(nbr > rate)), 3),
            "share_ratio_ge_1.5": round(float(np.nanmean(ratio >= 1.5)), 3),
            "share_ratio_ge_2": round(float(np.nanmean(ratio >= 2)), 3),
            "ratio_p50_p90_p99": [round(float(v), 2) for v in np.nanquantile(ratio, [.5, .9, .99])]}
    out[f"rate_gt{int(lv)}_per_year"] = {"p10_p50_p90_max": [round(float(v), 2) for v in
                                         np.quantile(rate, [.1, .5, .9, 1])]}
C.to_csv(ROOT / "out/day1_contrast_tract.csv", index=False)
out["seconds"] = round(time.time() - t0, 1)
json.dump(out, open(ROOT / "out/day1_pooled.json", "w"), indent=1)
print(json.dumps(out, indent=1))
