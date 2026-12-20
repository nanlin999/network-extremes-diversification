"""Angular estimates of kappa, the synchronisation share and the avoidance bounds for every tract.

Usage: python code/kappa_angular.py ROUTINE [--shift YEARS] [--radius target|max]
  ROUTINE: veraset_week | veraset_week_trim95 | lodes_2019 | lodes_2012
  --shift Y: destinations' smoke taken Y years later (circular), home unchanged (decoupled benchmark)
Avoidance bounds use each routine's 5 largest off-home destinations.
Main settings: alpha = 1/0.306 (pooled Day-1 GPD shape), k = 50 top days per routine (about 3.3 a year),
K = 400 candidate days kept for the bootstrap; 15-year block bootstrap, B = 300 (seed 20261215).
Sensitivity: k in {25, 100}, alpha in {2, 5}.
Outputs: veraset -> restricted/, lodes -> out/:  angular_<tag>.json (summaries), angular_<tag>_tract.npz
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import angular as A

ap = argparse.ArgumentParser()
ap.add_argument("routine"); ap.add_argument("--shift", type=int, default=0)
ap.add_argument("--radius", default="target")
ap.add_argument("--B", type=int, default=300)
args = ap.parse_args()
ROOT = Path(__file__).resolve().parents[1]
ALPHA = round(1 / 0.306, 3); ALPHAS = [2.0, ALPHA, 5.0]
K_MAIN, KS, KCAND, B = 50, [25, 50, 100], 400, args.B
rng = np.random.default_rng(20261215)
t0 = time.time()

S = np.load(ROOT / "data/S.npy")
T = S.shape[1]
year = pd.to_datetime(np.load(ROOT / "data/dates.npy")).year.to_numpy(); uy = np.unique(year)
geoid = np.load(ROOT / "data/geoid.npy"); n = geoid.size
acs = pd.read_parquet(ROOT.parent / "human-fire/data/processed/acs_tract_ca.parquet", columns=["geoid", "total_pop"])
pop = acs.set_index("geoid").total_pop.reindex(geoid).fillna(0).to_numpy().astype(float)
path = {"veraset_week": "restricted/W_veraset_week.npz",
        "veraset_week_trim95": "restricted/W_veraset_week_trim95.npz",
        "lodes_2019": "data/W_lodes_2019.npz", "lodes_2012": "data/W_lodes_2012.npz"}[args.routine]
W = sp.load_npz(ROOT / path).tocsr()
Sd = np.roll(S, args.shift * 365, axis=1) if args.shift else S

store = {nm: np.full((n, KCAND), np.nan) for nm in ["r", "lin", "home", "red", "evac"] + [f"ind_{a}" for a in ALPHAS]}
yr = np.zeros((n, KCAND), dtype=np.int16); kmax = np.zeros(n, int)
for i in range(n):
    a, b = W.indptr[i], W.indptr[i + 1]
    J, w = W.indices[a:b], W.data[a:b]
    if i not in J:                                       # make sure home is in the support
        J = np.r_[i, J]; w = np.r_[0.0, w]
    keep = w > 0
    if not keep[J == i][0]:
        keep[J == i] = True                              # home kept with weight 0 only if absent
    J, w = J[keep], w[keep]
    h = int(np.flatnonzero(J == i)[0])
    SJ = Sd[J].astype(np.float64); SJ[h] = S[i]
    tt = A.routine_terms(SJ, w, h, KCAND, radius=args.radius)
    m = tt["r"].size; kmax[i] = m
    for nm in ("r", "lin", "home", "red", "evac"):
        store[nm][i, :m] = tt[nm]
    for al in ALPHAS:
        store[f"ind_{al}"][i, :m] = A.ind_term(tt["theta"], w, al)
    yr[i, :m] = year[tt["day"]] - uy[0]
t_loop = time.time() - t0


def tract_est(alpha, k, mult=None):
    """Vectorised ratio estimates for all tracts; mult = year multiplicities (bootstrap) or None."""
    wt = np.ones((n, KCAND)) if mult is None else mult[yr].astype(float)
    wt[np.isnan(store["r"])] = 0.0
    cs = np.cumsum(wt, 1); we = np.clip(k - (cs - wt), 0, wt)
    pw = lambda x: np.nan_to_num(x) ** alpha
    den = (we * pw(store["home"])).sum(1)
    est = {nm: (we * pw(store[nm])).sum(1) / np.where(den > 0, den, np.nan) for nm in ("lin", "red", "evac")}
    est["ind"] = (we * np.nan_to_num(store[f"ind_{alpha}"])).sum(1) / np.where(den > 0, den, np.nan)
    return est


def pop_summary(est, alpha):
    ok = np.isfinite(est["lin"]) & np.isfinite(est["ind"]) & (pop > 0)
    pw_ = pop[ok] / pop[ok].sum()
    kb, ki = pw_ @ est["lin"][ok], pw_ @ est["ind"][ok]
    return {"kappa_bar": kb, "kappa_ind_bar": ki, "sync_share": 1 - ki / kb, "rho_bar": (kb - ki) / (1 - ki),
            "kappa_redirect_bar": pw_ @ est["red"][ok], "kappa_evac_bar": pw_ @ est["evac"][ok],
            "return_level_ratio_bar": pw_ @ est["lin"][ok] ** (1 / alpha),
            "pop_share_kappa_gt1": pw_ @ (est["lin"][ok] > 1), "pop_share_kappa_gt1.1": pw_ @ (est["lin"][ok] > 1.1),
            "n_tracts": int(ok.sum())}


rnd = lambda d: {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in d.items()}
out = {"routine": args.routine, "shift_years": args.shift, "radius": args.radius, "alpha_main": ALPHA,
       "k_main": K_MAIN, "K_candidates": KCAND, "tracts_with_fewer_than_k_positive_radius_days": int((kmax < K_MAIN).sum())}

main = tract_est(ALPHA, K_MAIN)
summ = pop_summary(main, ALPHA)
boots = []
for _ in range(B):
    mult = np.bincount(rng.integers(0, uy.size, uy.size), minlength=uy.size)
    boots.append(pop_summary(tract_est(ALPHA, K_MAIN, mult), ALPHA))
ci = {kk: [round(float(np.quantile([bb[kk] for bb in boots], q)), 4) for q in (.025, .975)]
      for kk in summ if kk != "n_tracts"}
out["main"] = {"estimate": rnd(summ), "boot95": ci}
main["rho"] = (main["lin"] - main["ind"]) / (1 - main["ind"])
out["tract_quantiles_p10_p50_p90"] = {nm: [round(float(v), 3) for v in np.nanquantile(main[nm], [.1, .5, .9])]
                                      for nm in ("lin", "ind", "rho", "red", "evac")}
out["sensitivity"] = {f"alpha{al}_k{k}": rnd(pop_summary(tract_est(al, k), al)) for al in ALPHAS for k in KS}

# Absolute return levels are NOT computed here: extrapolating from r_(k) with a pure Pareto tail is invalid
# at these levels (GPD scale/threshold ~0.9 >> xi = 0.31, so the tail is not yet Pareto-like; the two radius
# choices disagreed by a factor of 2). Absolute levels need the GPD margins; ratios (kappa, rho) do not.
out["seconds_loop"] = round(t_loop, 1); out["seconds"] = round(time.time() - t0, 1)

dest = ROOT / ("restricted" if args.routine.startswith("veraset") else "out")
tag = f"{args.routine}" + (f"_shift{args.shift}" if args.shift else "") + ("" if args.radius == "target" else f"_{args.radius}")
json.dump(out, open(dest / f"angular_{tag}.json", "w"), indent=1)
np.savez_compressed(dest / f"angular_{tag}_tract.npz", geoid=geoid, **{nm: main[nm] for nm in main})
print(json.dumps({k: out[k] for k in ("main", "tract_quantiles_p10_p50_p90", "seconds_loop", "seconds")}, indent=1))
