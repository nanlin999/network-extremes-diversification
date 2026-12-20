"""How far is far enough? Hypothetical routines that send the time away from home to places at a set distance.

Usage: python code/distance_routines.py [--K 20] [--B 100]

For each distance d, every tract keeps its LODES 2019 home share w_ii and spreads its off-home time 1 - w_ii equally
over K destination tracts drawn (with probability proportional to population, without replacement) from the ring of
tracts whose centroids are 0.8d-1.25d km away. Tracts with fewer than K tracts in the ring use all of them; tracts
with an empty ring are left out at that distance. A reference row recomputes the observed LODES 2019 routines.

Estimator: counting at each tract's GPD-fitted 1- and 3-year levels of S_i (the levels saved by
code/kappa_level.py in out/level_lodes_2019_tract.npz; they depend on the smoke record only), with the decoupled
benchmark shifting destinations by 3, 6, 9 and 12 seasons, exactly as in code/kappa_level.py. Population means over
tracts that travel. Intervals: fixed-level season-block percentiles (B draws); these are known to be too narrow
(simulation coverage 0.73-0.92) and are only a rough guide.

Public data only (smoke, LODES home shares, tract centroids and ACS population): no Veraset quantities.
Output: out/distance_routines.json
"""
import argparse, json, time
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(); ap.add_argument("--K", type=int, default=20); ap.add_argument("--B", type=int, default=100)
ap.add_argument("--dists", default="5,10,25,50,100,200,400")
ap.add_argument("--out", default="out/distance_routines.json")
ap.add_argument("--task", type=int, default=None, help="RIS array task: run only distance number TASK (1-based) of --dists, write out/sync_curve/d<d>km.json, skip the observed row")
ap.add_argument("--refit", action="store_true", help="intervals with return levels refitted in every draw (out/boot_levels.npz), widened by the small-sample factor")
args = ap.parse_args()
DISTS = [float(x) for x in args.dists.split(",")]
SHIFTS = (3, 6, 9, 12); R_YEARS = (1.0, 3.0); LEV_COL = {1.0: 2, 3.0: 3}      # columns of the saved level array
t0 = time.time(); rng = np.random.default_rng(20261219)

S = np.load(ROOT / "data/S.npy").astype(np.float64); n, T = S.shape
year = pd.to_datetime(np.load(ROOT / "data/dates.npy")).year.to_numpy(); uy = np.unique(year)
yi = np.searchsorted(uy, year); NY = uy.size; DPY = T / NY
geoid = np.load(ROOT / "data/geoid.npy").astype(str)
z = np.load(ROOT / "out/level_lodes_2019_tract.npz", allow_pickle=True)
assert (z["geoid"].astype(str) == geoid).all()
lev = z["level"]
CP = ROOT / "out/tract_centroids_pop.npz"          # public tract centroids (km) and ACS population, built on the Mac
if CP.exists():
    zc = np.load(CP, allow_pickle=True); assert (zc["geoid"].astype(str) == geoid).all(); pop = zc["pop"]
else:
    acs = pd.read_parquet(ROOT.parent / "human-fire/data/processed/acs_tract_ca.parquet", columns=["geoid", "total_pop"])
    pop = acs.set_index("geoid").total_pop.reindex(geoid).fillna(0).to_numpy().astype(float)
W0 = sp.load_npz(ROOT / "data/W_lodes_2019.npz").tocsr(); wii0 = W0.diagonal()

# ---- tract centroids (area-weighted centroid of the largest polygon), in km on a local projection ---------
if CP.exists():
    X = zc["xy_km"]
else:
    geo = json.load(open(ROOT.parent / "human-fire/data/processed/tracts_ca.geojson"))
    cen = {}
    for f in geo["features"]:
        gm = f["geometry"]; polys = [gm["coordinates"]] if gm["type"] == "Polygon" else gm["coordinates"]
        best = None
        for p in polys:
            x, y = np.asarray(p[0]).T; a = x * np.roll(y, -1) - np.roll(x, -1) * y; A = a.sum() / 2
            if A == 0:
                continue
            c = ((x + np.roll(x, -1)) * a).sum() / (6 * A), ((y + np.roll(y, -1)) * a).sum() / (6 * A)
            if best is None or abs(A) > best[0]:
                best = (abs(A), c)
        cen[f["properties"]["geoid"]] = best[1]
    C = np.array([cen[g] for g in geoid])
    lat0 = np.deg2rad(37.0)
    X = np.c_[C[:, 0] * 111.32 * np.cos(lat0), C[:, 1] * 110.57]                       # km

# ---- counting machinery (as in code/kappa_level.py) --------------------------------------------------------
def yearly_counts(Y, x):
    M = Y > x[:, None]
    return np.stack([M[:, yi == y].sum(1) for y in range(NY)], 1).astype(float)

cS = {r: yearly_counts(S, lev[:, LEV_COL[r]]) for r in R_YEARS}
S_shift = {s: np.roll(S, -int(round(DPY * s)), axis=1) for s in SHIFTS}
boots = [np.bincount(rng.integers(0, NY, NY), minlength=NY) for _ in range(args.B)]


# ---- refitted-level bootstrap (as kappa_level.py refit_boot): levels refitted in each season resample ------------
from scipy.stats import t as tdist
F = tdist.ppf(0.975, NY - 1) * np.sqrt(NY / (NY - 1)) / 1.96       # small-sample widening factor (1.133 for 15)
if args.refit:
    zb = np.load(ROOT / "out/boot_levels.npz"); DRAWS, LB = zb["draws"], zb["levels"]
    assert zb["r_years"].tolist() == [0.1, 0.3, 1.0, 3.0] and LB.shape[1] == n
    MC = [LEV_COL[r] for r in R_YEARS]
    THR = np.fmin(np.nanmin(LB[:, :, MC], axis=(0, 2)), np.nanmin(lev[:, MC], 1)); THR = np.where(np.isfinite(THR), THR, np.inf)


def cand(Xm):
    r, c = np.nonzero(Xm > THR[:, None]); return r, c, Xm[r, c], yi[c]


def refit_draws(cE_, cD_, travels, dest):
    cS_ = cand(S)
    out = {r: np.full((len(DRAWS), 4), np.nan) for r in R_YEARS}

    def count(c, mult, lv, joint=False):
        r, cc, v, y = c
        hit = v > lv[r]
        if joint:
            hit &= S[dest[r], cc] > lv[dest[r]]
        return np.bincount(r, weights=hit * mult[y], minlength=n)
    for b, dr_ in enumerate(DRAWS):
        mult = np.bincount(dr_, minlength=NY).astype(float)
        for r in R_YEARS:
            lv = LB[b, :, LEV_COL[r]]; lv = np.where(np.isfinite(lv), lv, np.inf)
            nS = count(cS_, mult, lv); nE = count(cE_, mult, lv); nD = np.mean([count(c, mult, lv) for c in cD_], 0)
            with np.errstate(invalid="ignore", divide="ignore"):
                k = np.where(nS > 0, nE / nS, np.nan); d = np.where(nS > 0, nD / nS, np.nan)
                c = np.where(nS > 0, count(cS_, mult, lv, True) / nS, np.nan) if dest is not None else np.full(n, np.nan)
            ok = travels & np.isfinite(k) & np.isfinite(d) & (pop > 0)
            pw = pop[ok] / pop[ok].sum(); kb, db = pw @ k[ok], pw @ d[ok]
            ok2 = ok & np.isfinite(c)
            cb = (pop[ok2] @ c[ok2]) / pop[ok2].sum() if ok2.any() else np.nan
            out[r][b] = (kb, db, (kb - db) / (1 - db), cb)
    return out


def evaluate(W, travels, dest=None):
    wii = W.diagonal(); Woff = (W - sp.diags(wii)).tocsr(); Woff.eliminate_zeros()
    E = W @ S
    cand_E, cand_D = (cand(E), []) if args.refit else (None, None)
    cE = {r: yearly_counts(E, lev[:, LEV_COL[r]]) for r in R_YEARS}; del E
    cD = {r: np.zeros((n, NY)) for r in R_YEARS}
    for s in SHIFTS:
        D = wii[:, None] * S + Woff @ S_shift[s]
        if args.refit:
            cand_D.append(cand(D))
        for r in R_YEARS:
            cD[r] += yearly_counts(D, lev[:, LEV_COL[r]]) / len(SHIFTS)
        del D

    cJ = {}
    if dest is not None:                      # pairwise chi at the same levels: #{S_i > x_i, S_j > x_j} / #{S_i > x_i}
        for r in R_YEARS:
            x = lev[:, LEV_COL[r]]; M = (S > x[:, None]) & (S[dest] > x[dest][:, None])
            cJ[r] = np.stack([M[:, yi == y].sum(1) for y in range(NY)], 1).astype(float)

    def summ(mult):
        out = {}
        for r in R_YEARS:
            nS = cS[r] @ mult
            with np.errstate(invalid="ignore", divide="ignore"):
                k = (cE[r] @ mult) / np.where(nS > 0, nS, np.nan); d = (cD[r] @ mult) / np.where(nS > 0, nS, np.nan)
            ok = travels & np.isfinite(k) & np.isfinite(d) & (pop > 0)
            pw = pop[ok] / pop[ok].sum(); kb, db = pw @ k[ok], pw @ d[ok]
            if dest is not None:
                with np.errstate(invalid="ignore", divide="ignore"):
                    c = (cJ[r] @ mult) / np.where(nS > 0, nS, np.nan)
                ok2 = ok & np.isfinite(c); pw2 = pop[ok2] / pop[ok2].sum()
                pr = pop[ok2] * (1 - d[ok2]); pr = pr / pr.sum()          # weights p_i (1 - kappa_dec_i)
                out[r] = (kb, db, (kb - db) / (1 - db), pw2 @ c[ok2], pr @ c[ok2])
            else:
                out[r] = (kb, db, (kb - db) / (1 - db), np.nan, np.nan)
        return out

    est = summ(np.ones(NY))
    refit = refit_draws(cand_E, cand_D, travels, dest) if args.refit else None
    bs = [summ(m) for m in boots]
    res = {}
    for r in R_YEARS:
        kb, db, rho, chi, chi_w = est[r]
        arr = np.array([b[r] for b in bs])
        q = lambda v: [round(float(np.nanquantile(v, .025)), 4), round(float(np.nanquantile(v, .975)), 4)]
        res[f"r{r}"] = {"kappa_bar": round(float(kb), 4), "kappa_dec_bar": round(float(db), 4),
                        "realized_relief": round(float(1 - kb), 4), "potential_relief": round(float(1 - db), 4),
                        "rho_bar": round(float(rho), 4), "chi_bar": round(float(chi), 4),
                        "chi_bar_relief_weighted": round(float(chi_w), 4),
                        "fixed_percentile95": {"realized_relief": q(1 - arr[:, 0]), "potential_relief": q(1 - arr[:, 1]),
                                               "rho_bar": q(arr[:, 2]), "chi_bar": q(arr[:, 3])}}
        if refit is not None:
            A = refit[r]; ests = {"realized_relief": 1 - kb, "potential_relief": 1 - db, "rho_bar": rho, "chi_bar": chi,
                                  "rho_minus_chi": rho - chi}
            cols = {"realized_relief": lambda a: 1 - a[:, 0], "potential_relief": lambda a: 1 - a[:, 1],
                    "rho_bar": lambda a: a[:, 2], "chi_bar": lambda a: a[:, 3], "rho_minus_chi": lambda a: a[:, 2] - a[:, 3]}
            res[f"r{r}"]["refit95_widened"] = {}
            for nm, fn in cols.items():
                v = fn(A); e = ests[nm]
                if not np.isfinite(e):
                    continue
                lo, hi = np.nanquantile(v, .025), np.nanquantile(v, .975)
                res[f"r{r}"]["refit95_widened"][nm] = [round(float(e - F * (e - lo)), 4), round(float(e + F * (hi - e)), 4)]
    return res


out = {"K": args.K, "B": args.B, "shifts_years": SHIFTS, "ring": "0.8d-1.25d km, destinations drawn by population",
       "home_share": "LODES 2019 w_ii", "rows": {}}
if not CP.exists():
    np.savez_compressed(CP, geoid=geoid, pop=pop, xy_km=X)
trav0 = np.asarray(((W0 - sp.diags(wii0)) > 0).sum(1)).ravel() > 0
if args.task is None:
    t = time.time(); out["rows"]["observed_lodes_2019"] = evaluate(W0, trav0)
    out["rows"]["observed_lodes_2019"]["seconds"] = round(time.time() - t, 1)
    print("observed", out["rows"]["observed_lodes_2019"], flush=True)
else:
    DISTS = [DISTS[args.task - 1]]
    TASK_OUT = ROOT / f"out/sync_curve/d{int(DISTS[0])}km.json"
    if TASK_OUT.exists():
        print("exists", TASK_OUT); raise SystemExit

for d in DISTS:
    rng_d = np.random.default_rng(20261219 + int(d))          # destination draws reproducible per distance
    t = time.time(); rows, cols, vals = [], [], []; n_empty = 0; n_small = 0
    for i in range(n):
        dist = np.hypot(*(X - X[i]).T)
        ring = np.flatnonzero((dist >= 0.8 * d) & (dist <= 1.25 * d) & (pop > 0))
        if ring.size == 0:
            n_empty += 1; rows.append(i); cols.append(i); vals.append(1.0); continue
        if ring.size <= args.K:
            pick = ring; n_small += 1
        else:
            pick = rng_d.choice(ring, args.K, replace=False, p=pop[ring] / pop[ring].sum())
        rows += [i] * (pick.size + 1); cols += [i] + list(pick)
        vals += [wii0[i]] + [(1 - wii0[i]) / pick.size] * pick.size
    W = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    trav = np.asarray(((W - sp.diags(W.diagonal())) > 0).sum(1)).ravel() > 0
    dest = None
    if args.K == 1:                               # single destination per tract: record it for pairwise chi
        Woff_ = (W - sp.diags(W.diagonal())).tocsr(); dest = np.arange(n)
        has = np.diff(Woff_.indptr) > 0; dest[has] = Woff_.indices[Woff_.indptr[:-1][has]]
    res = evaluate(W, trav, dest)
    res.update({"n_tracts_empty_ring": n_empty, "n_tracts_fewer_than_K": n_small, "seconds": round(time.time() - t, 1)})
    out["rows"][f"d{int(d)}km"] = res
    print(d, res, flush=True)

out["seconds_total"] = round(time.time() - t0, 1)
import platform; out["machine"] = platform.node(); out["numpy"] = np.__version__
if args.task is not None:
    TASK_OUT.parent.mkdir(exist_ok=True); json.dump(out, open(TASK_OUT, "w"), indent=1)
else:
    json.dump(out, open(ROOT / args.out, "w"), indent=1)
print("total seconds", out["seconds_total"])
