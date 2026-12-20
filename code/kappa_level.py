"""Finite-level kappa(x) and rho(x) for every California tract (estimand decided 15 Dec 2026).

Usage: python code/kappa_level.py ROUTINE [--B 300] [--total] [--refit]
  --refit: also give intervals with the return levels refitted in each bootstrap draw (added 18 Dec 2026),
           from out/boot_levels.npz (code/boot_levels.py, run on RIS from the public smoke record only). The
           simulation showed that holding the levels fixed makes the intervals too narrow when neighbouring
           tracts share their record. Bootstrap draws are saved to <dest>/level_<routine>_boot.npz.
  --total: robustness check on total PM2.5 = S + monthly background (data/bg_monthly.npz, built by
           code/build_background.py); levels, counts and the decoupled benchmark are all recomputed on the total,
           and outputs get the suffix _total.
  ROUTINE: veraset_week | lodes_2019 | lodes_2012
Outputs: veraset -> restricted/, lodes -> out/ :  level_<routine>.json (summaries), level_<routine>_tract.npz

Estimators (chosen from the simulation study, code/sim/, 17 Dec 2026):
  kappa-bar(x): counting at the GPD-fitted r-year level x_i(r) of S_i (sim name cntg1):
                kappa_i = #{t: E_it > x} / #{t: S_it > x}. The level comes from a per-tract GPD fit
                (code/sim/sim_lib.gpd_fit: runs-declustered excesses over the 90% quantile of positive days);
                the empirical order statistic as threshold biases kappa upwards when E and S move together.
                Reported for r = 0.1, 0.3, 1, 3 years (the kappa(x) curve; r = 1 is the main level). The GPD
                threshold is exceeded about 2 times a year (median tract), so for levels below it (r = 0.1, 0.3)
                the empirical quantile is used instead (50+ exceedances, small order-statistic bias).
  rho-bar(x):   (kappa-bar - kappa_dec-bar) / (1 - kappa_dec-bar), with the decoupled benchmark
                Edec_i = w_ii S_i + sum_{j != i} w_ij S_j(t + 365 s), s in SHIFTS (circular), averaged over s.
                Two versions: counting (as above) and angular (sim names ang25 / angdec25: target radius
                max(S_i, E_i), top 25 days, decoupled top 100 of the 4 stacked shifted records). The angular
                version was the more reliable for rho-bar in the simulation.
  tract kappa_i (maps): angular ang25 rescaled so that its population mean equals the counted kappa-bar
                at the 1-year level (sim check: lowest tract RMSE in 3 of 4 scenarios).
alpha = 1/0.306 (pooled Day-1 GPD shape) for the angular terms.
Uncertainty: 15 season blocks, B bootstrap resamples (seed 20261217); levels held at full-sample values.
Everything is vectorised over tracts: the angular ratios need only S_i / r and E_i / r per day.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code/sim"))
import sim_lib as L

ap = argparse.ArgumentParser(); ap.add_argument("routine"); ap.add_argument("--B", type=int, default=300)
ap.add_argument("--total", action="store_true")
ap.add_argument("--refit", action="store_true")
ap.add_argument("--drop-year", type=int, default=None, help="leave one fire season out (sensitivity check)")
args = ap.parse_args()
ALPHA = round(1 / 0.306, 3); SHIFTS = (3, 6, 9, 12); R_YEARS = (0.1, 0.3, 1.0, 3.0); KA, KC = 25, 200
rng = np.random.default_rng(20261217); t0 = time.time()

S = np.load(ROOT / "data/S.npy").astype(np.float64)
year = pd.to_datetime(np.load(ROOT / "data/dates.npy")).year.to_numpy()
KEEP = np.ones(year.size, bool) if args.drop_year is None else year != args.drop_year
assert not (args.refit and args.drop_year), "--refit uses 15-season level draws; not available with --drop-year"
S = S[:, KEEP]; year = year[KEEP]; n, T = S.shape
uy = np.unique(year); yi = np.searchsorted(uy, year)
NY = uy.size; DPY = T / NY
if args.total:                                    # add the tract's monthly background to every day of the month
    bgz = np.load(ROOT / "data/bg_monthly.npz")
    assert (bgz["geoid"] == np.load(ROOT / "data/geoid.npy")).all()
    dts = pd.to_datetime(np.load(ROOT / "data/dates.npy")); ymd = (dts.year * 100 + dts.month).to_numpy()[KEEP]
    S += bgz["background"][:, np.searchsorted(bgz["ym"], ymd)]
SUF = ("_total" if args.total else "") + (f"_no{args.drop_year}" if args.drop_year else "")
geoid = np.load(ROOT / "data/geoid.npy")
acs = pd.read_parquet(ROOT.parent / "human-fire/data/processed/acs_tract_ca.parquet", columns=["geoid", "total_pop"])
pop = acs.set_index("geoid").total_pop.reindex(geoid).fillna(0).to_numpy().astype(float)
path = {"veraset_week": "restricted/W_veraset_week.npz", "lodes_2019": "data/W_lodes_2019.npz",
        "lodes_2012": "data/W_lodes_2012.npz"}[args.routine]
W = sp.load_npz(ROOT / path).tocsr()
wii = W.diagonal(); Woff = (W - sp.diags(wii)).tocsr(); Woff.eliminate_zeros()
travels = np.asarray((Woff > 0).sum(1)).ravel() > 0                  # tracts with any off-home time
E = W @ S

# ---- levels from per-tract GPD fits ---------------------------------------------------------------------
lev = np.full((n, len(R_YEARS)), np.nan)
for i in range(n):
    p = L.gpd_fit(S[i])
    if p is not None:                 # GPD level where it applies (rarer than the threshold), else empirical
        lev[i] = [L.gpd_quantile(p, 1 / (DPY * r)) if 1 / (DPY * r) < p[3] else np.quantile(S[i], 1 - 1 / (DPY * r))
                  for r in R_YEARS]
t_gpd = time.time() - t0


def yearly_counts(X, x):
    """n x NY counts of X_it > x_i per season."""
    M = X > x[:, None]
    return np.stack([M[:, yi == y].sum(1) for y in range(NY)], 1).astype(float)


cS = [yearly_counts(S, lev[:, m]) for m in range(len(R_YEARS))]
cE = [yearly_counts(E, lev[:, m]) for m in range(len(R_YEARS))]
cD = [np.zeros((n, NY)) for _ in R_YEARS]


def top_terms(Y, KK):
    """Top-KK days of r = max(S_i, Y_i) per tract: returns r, Y/r, S/r, season (n x KK, sorted by r)."""
    r = np.maximum(S, Y)
    idx = np.argpartition(-r, KK - 1, axis=1)[:, :KK]
    rr = np.take_along_axis(r, idx, 1); o = np.argsort(-rr, 1); idx = np.take_along_axis(idx, o, 1)
    rr = np.take_along_axis(r, idx, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        lin = np.take_along_axis(Y, idx, 1) / rr; home = np.take_along_axis(S, idx, 1) / rr
    bad = rr <= 0
    lin[bad] = np.nan; home[bad] = np.nan
    return rr, lin, home, yi[idx]


aj = top_terms(E, KC)
dec_parts = []
for s in SHIFTS:
    roll = int(round(DPY * s))
    D = wii[:, None] * S + Woff @ np.roll(S, -roll, axis=1)
    for m in range(len(R_YEARS)):
        cD[m] += yearly_counts(D, lev[:, m]) / len(SHIFTS)
    dec_parts.append(top_terms(D, KC))
    del D
rr = np.concatenate([p[0] for p in dec_parts], 1); o = np.argsort(-rr, 1)
ad = tuple(np.take_along_axis(np.concatenate([p[j] for p in dec_parts], 1), o, 1) for j in range(4))
t_terms = time.time() - t0


def ang(terms, k, mult):
    rr_, lin, home, yy = terms
    wt = mult[yy].astype(float); wt[np.isnan(home)] = 0
    cs = np.cumsum(wt, 1); we = np.clip(k - (cs - wt), 0, wt)
    den = (we * np.nan_to_num(home) ** ALPHA).sum(1)
    return (we * np.nan_to_num(lin) ** ALPHA).sum(1) / np.where(den > 0, den, np.nan)


def cnt(m, mult):
    nS = cS[m] @ mult
    with np.errstate(invalid="ignore", divide="ignore"):
        return (cE[m] @ mult) / np.where(nS > 0, nS, np.nan), (cD[m] @ mult) / np.where(nS > 0, nS, np.nan)


def pbar(k, d):
    ok = travels & np.isfinite(k) & np.isfinite(d) & (pop > 0)
    pw = pop[ok] / pop[ok].sum(); kb, db = pw @ k[ok], pw @ d[ok]
    return kb, (kb - db) / (1 - db)


def summaries(mult):
    out = {}
    for m, r in enumerate(R_YEARS):
        out[f"cnt_r{r}"] = pbar(*cnt(m, mult))
    out["ang25"] = pbar(ang(aj, KA, mult), ang(ad, len(SHIFTS) * KA, mult))
    return out


one = np.ones(NY, int)
est = summaries(one)
boots = [summaries(np.bincount(rng.integers(0, NY, NY), minlength=NY)) for _ in range(args.B)]
ci = {k: {"kappa_bar": [round(float(np.nanquantile([b[k][0] for b in boots], q)), 4) for q in (.025, .975)],
          "rho_bar": [round(float(np.nanquantile([b[k][1] for b in boots], q)), 4) for q in (.025, .975)]} for k in est}

def refit_boot():
    """Counted kappa-bar and rho-bar for each draw in out/boot_levels.npz, with that draw's refitted levels.
    Only values that can exceed some level in some draw are kept (sparse), so each draw is a short comparison."""
    z = np.load(ROOT / "out/boot_levels.npz"); draws, LB = z["draws"], z["levels"]          # B x NY, B x n x R
    assert LB.shape[1:] == lev.shape and z["r_years"].tolist() == list(R_YEARS)
    # The 0.1-year level is an empirical quantile that is 0 in some resamples for about half the tracts, which
    # would make every smoky day a candidate; with about 150 exceedances its level uncertainty is negligible, so
    # it keeps the fixed-level interval and the refit is done for r >= 0.3 only.
    MR = [m for m, r in enumerate(R_YEARS) if r >= 0.3]
    thr = np.fmin(np.nanmin(LB[:, :, MR], axis=(0, 2)), np.nanmin(lev[:, MR], 1))           # per tract
    thr = np.where(np.isfinite(thr), thr, np.inf)

    def cand(X):
        r, c = np.nonzero(X > thr[:, None]); return r, X[r, c], yi[c]
    cs, ce = cand(S), cand(E)
    cds = []
    for s in SHIFTS:
        D = wii[:, None] * S + Woff @ np.roll(S, -int(round(DPY * s)), axis=1); cds.append(cand(D)); del D

    def count(c, mult, lv):
        r, v, y = c
        return np.bincount(r, weights=(v > lv[r]) * mult[y], minlength=n)
    out = np.full((len(draws), len(R_YEARS), 2), np.nan)
    for b, d in enumerate(draws):
        mult = np.bincount(d, minlength=NY).astype(float)
        for m in MR:
            lv = np.where(np.isfinite(LB[b, :, m]), LB[b, :, m], np.inf)
            nS = count(cs, mult, lv); nE = count(ce, mult, lv)
            nD = np.mean([count(c, mult, lv) for c in cds], 0)
            with np.errstate(invalid="ignore", divide="ignore"):
                k = np.where(nS > 0, nE / nS, np.nan); dd = np.where(nS > 0, nD / nS, np.nan)
            out[b, m] = pbar(k, dd)
    return out


if args.refit:
    t_rf = time.time()
    rb = refit_boot()
    fixed = np.array([[b[f"cnt_r{r}"] for r in R_YEARS] for b in boots])                  # B x R x 2
    for m, r in enumerate(R_YEARS):
        if r < 0.3:
            continue
        ci[f"cnt_r{r}"]["refit_draws_percentile"] = {
            q: [round(float(np.nanquantile(rb[:, m, j], p)), 4) for p in (.025, .975)]
            for j, q in enumerate(("kappa_bar", "rho_bar"))}
        ci[f"cnt_r{r}"]["refit_se"] = {q: round(float(np.nanstd(rb[:, m, j], ddof=1)), 4)
                                       for j, q in enumerate(("kappa_bar", "rho_bar"))}
        ci[f"cnt_r{r}"]["fixed_se"] = {q: round(float(np.nanstd(fixed[:, m, j], ddof=1)), 4)
                                       for j, q in enumerate(("kappa_bar", "rho_bar"))}
    dest_ = ROOT / ("restricted" if args.routine.startswith("veraset") else "out")
    np.savez_compressed(dest_ / f"level_{args.routine}{SUF}_boot.npz", refit=rb, fixed=fixed, r_years=np.array(R_YEARS),
                        est=np.array([est[f"cnt_r{r}"] for r in R_YEARS]))
    print(f"refit bootstrap: {time.time() - t_rf:.1f} s")

# tract-level kappa_i at the 1-year level: angular, rescaled to the counted population mean
k_ang = ang(aj, KA, one); k_dec = ang(ad, len(SHIFTS) * KA, one)
k_cnt, d_cnt = cnt(R_YEARS.index(1.0), one)
ok = travels & np.isfinite(k_ang) & np.isfinite(k_cnt) & (pop > 0); pw = pop[ok] / pop[ok].sum()
k_map = k_ang * (pw @ k_cnt[ok]) / (pw @ k_ang[ok])
with np.errstate(invalid="ignore", divide="ignore"):
    rho_ang = (k_ang - k_dec) / (1 - k_dec)

rnd = lambda v: [round(float(x), 4) for x in v]
res = {"routine": args.routine, "field": "total PM2.5 (smoke + monthly background)" if args.total else "smoke PM2.5", "alpha": ALPHA, "shifts_years": SHIFTS, "k_angular": KA, "B": args.B,
       "n_tracts_used": int(ok.sum()), "n_tracts_no_travel": int((~travels).sum()),
       "n_tracts_no_gpd": int(np.isnan(lev[:, 0]).sum()),
       "median_level_ug_m3_by_r": dict(zip(map(str, R_YEARS), rnd(np.nanmedian(lev, 0)))),
       "estimates": {k: {"kappa_bar": round(float(v[0]), 4), "rho_bar": round(float(v[1]), 4), "boot95": ci[k]}
                     for k, v in est.items()},
       "tract_map_1y": {"kappa_p10_p50_p90": rnd(np.nanquantile(k_map[ok], [.1, .5, .9])),
                        "pop_share_kappa_gt1_point_estimates_noisy": round(float(pw @ (k_map[ok] > 1)), 4),
                        "rho_ang_p10_p50_p90": rnd(np.nanquantile(rho_ang[ok], [.1, .5, .9]))},
       "seconds_gpd": round(t_gpd, 1), "seconds_terms": round(t_terms, 1), "seconds": round(time.time() - t0, 1)}
dest = ROOT / ("restricted" if args.routine.startswith("veraset") else "out")
json.dump(res, open(dest / f"level_{args.routine}{SUF}.json", "w"), indent=1)
np.savez_compressed(dest / f"level_{args.routine}{SUF}_tract.npz", geoid=geoid, level=lev, kappa_map_1y=k_map,
                    kappa_cnt_1y=k_cnt, kappa_dec_cnt_1y=d_cnt, kappa_ang=k_ang, kappa_dec_ang=k_dec)
print(json.dumps(res, indent=1))
