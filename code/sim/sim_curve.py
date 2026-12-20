"""Simulation check of the synchronization-curve intervals (added 19 Dec 2026).

Usage (from the project root):
  python code/sim/sim_curve.py truth SCENARIO          finite-level truth from 3,000 simulated years
                                                       -> sim_out/curve/truth_<scen>.npz
  python code/sim/sim_curve.py rep SCENARIO REP [B]    one 15-season replicate with B refitted-level bootstrap draws
                                                       -> sim_out/curve/<scen>/rep_<REP>.npz
Both skip themselves if their output exists (restartable).

Design. Region, field and scenarios as in sim_lib (1,000 tracts, synthetic data only). For each distance d in DISTS
every tract gets one destination drawn uniformly from the tracts whose centroids are 0.8d-1.25d km away (fixed
across replicates: seed 4242 + d), with home share W_HOME. At the true 1-year level x_i of each tract
(sim_out/levels/<scen>.npz, from 10,000 simulated years):
  kappa_i  = P(E_i > x_i) / P(S_i > x_i),  E_i = w S_i + (1 - w) S_j
  kdec_i   = the same with S_j from an independent record
  chi_i    = P(S_j > x_j | S_i > x_i)
and the targets are rho-bar(d) = (kappa-bar - kdec-bar) / (1 - kdec-bar), chi-bar(d) and their difference
(plain means over tracts with a destination, as in the main simulation).

Estimator in each replicate: as in the application. Levels from per-tract GPD fits (sim_lib.gpd_fit), counting,
decoupled benchmark by shifting the destination record 3, 6, 9 and 12 seasons. Intervals: season-block bootstrap
with every tract's level refitted in each draw, percentile interval widened by
f = t_{Y-1,.975} sqrt(Y/(Y-1)) / 1.96 (1.133 for Y = 15). Replicate records use the seeds of sim_task.py /
sim_boot.py (20261216 + 1000 k + REP); the bootstrap uses seed + 8,000,000.
"""
import sys, time, platform
from pathlib import Path
import numpy as np, scipy
from scipy.stats import t as tdist
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim_lib as L

DISTS = (5.0, 10.0, 20.0, 40.0, 60.0)
W_HOME = 0.9
SHIFTS = (3, 6, 9, 12)
LEV_COL = 2                                     # r = 1 year in sim_out/levels (r_years 0.1, 0.3, 1, 3, 10)
root = Path.cwd(); OUT = root / "sim_out" / "curve"


def destinations(xy):
    D = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
    dest = {}
    for d in DISTS:
        rng = np.random.default_rng(4242 + int(d))
        dj = np.full(len(xy), -1)
        for i in range(len(xy)):
            ring = np.flatnonzero((D[i] >= 0.8 * d) & (D[i] <= 1.25 * d))
            if ring.size:
                dj[i] = rng.choice(ring)
        dest[d] = dj
    return dest


def counts(S, Sdec_list, lev, dj, idx=None):
    """Per-tract counts on days idx: nS, nE, nD (mean over decoupled records), nJ (joint)."""
    if idx is not None:
        S = S[:, idx]; Sdec_list = [X[:, idx] for X in Sdec_list]
    ok = dj >= 0; j = np.where(ok, dj, 0)
    over = S > lev[:, None]
    nS = over.sum(1).astype(float)
    nE = ((W_HOME * S + (1 - W_HOME) * S[j]) > lev[:, None]).sum(1).astype(float)
    nD = np.mean([((W_HOME * S + (1 - W_HOME) * X[j]) > lev[:, None]).sum(1) for X in Sdec_list], 0)
    nJ = (over & over[j]).sum(1).astype(float)
    return nS, nE, nD, nJ, ok


def summarize(nS, nE, nD, nJ, ok):
    g = ok & (nS > 0)
    k, dd, c = nE[g] / nS[g], nD[g] / nS[g], nJ[g] / nS[g]
    kb, db = k.mean(), dd.mean()
    rho = (kb - db) / (1 - db)
    return np.array([rho, c.mean(), rho - c.mean(), kb, db])


def truth(scen):
    f = OUT / f"truth_{scen}.npz"
    if f.exists():
        print("exists", f); return
    f.parent.mkdir(parents=True, exist_ok=True); t0 = time.time()
    k = list(L.SCEN).index(scen); rng = np.random.default_rng(888_000 + k)
    g, xy, W = L.geometry(root / "inputs"); sc = L.SCEN[scen]
    Lc = L.chol_field(xy, sc["lam_km"], sc["sigma"])
    lev = np.load(root / "sim_out" / "levels" / f"{scen}.npz")["levels"][:, LEV_COL]
    dest = destinations(xy)
    L.T_YEARS = 100
    acc = {d: np.zeros((4, len(xy))) for d in DISTS}
    prev = None
    first = None
    nblock = 30
    blocks = []
    for b in range(nblock):
        S, _ = L.simulate(xy, sc, rng, L=Lc)
        S = S.astype(np.float32)
        if b == 0:
            first = S
        if prev is not None:
            for d in DISTS:
                nS, nE, nD, nJ, ok = counts(prev, [S], lev, dest[d])
                acc[d] += np.stack([nS, nE, nD, nJ])
        prev = S
    for d in DISTS:                               # last block paired with the first (cyclic; blocks independent)
        nS, nE, nD, nJ, ok = counts(prev, [first], lev, dest[d])
        acc[d] += np.stack([nS, nE, nD, nJ])
    tr = np.array([summarize(*acc[d], dest[d] >= 0) for d in DISTS])
    np.savez_compressed(f, truth=tr, dists=np.array(DISTS), years=100 * nblock, seconds=time.time() - t0,
                        host=platform.node(), cols=np.array(["rho", "chi", "rho_minus_chi", "kappa", "kappa_dec"]))
    print(scen, "truth", dict(zip(DISTS, tr[:, :3].round(4).tolist())), f"{time.time() - t0:.0f} s")


def level(x, DPY):
    p = L.gpd_fit(x)
    if p is None:
        return np.nan
    v = L.gpd_quantile(p, 1 / DPY)
    return v if np.isfinite(v) else np.nan


def rep(scen, r, B):
    f = OUT / scen / f"rep_{r:04d}.npz"
    if f.exists():
        print("exists", f); return
    f.parent.mkdir(parents=True, exist_ok=True); t0 = time.time()
    k = list(L.SCEN).index(scen); seed = 20261216 + 1000 * k + r
    rng = np.random.default_rng(seed)
    g, xy, W = L.geometry(root / "inputs"); n = len(xy)
    S, year = L.simulate(xy, L.SCEN[scen], rng)
    S = S.astype(np.float32)
    T = S.shape[1]; NY = np.unique(year).size; DPY = T // NY
    days = np.arange(T).reshape(NY, DPY)
    Sdec = [np.roll(S, -DPY * s, axis=1) for s in SHIFTS]
    dest = destinations(xy)
    lev0 = np.array([level(S[i], DPY) for i in range(n)])
    est = np.array([summarize(*counts(S, Sdec, np.where(np.isfinite(lev0), lev0, np.inf), dest[d])) for d in DISTS])
    brng = np.random.default_rng(seed + 8_000_000)
    draws = np.full((B, len(DISTS), 5), np.nan)
    for b in range(B):
        idx = days[brng.integers(0, NY, NY)].ravel()
        Sb = S[:, idx]; Sdb = [X[:, idx] for X in Sdec]          # slice once per draw
        levb = np.array([level(Sb[i], DPY) for i in range(n)])
        levb = np.where(np.isfinite(levb), levb, np.inf)
        for m, d in enumerate(DISTS):
            draws[b, m] = summarize(*counts(Sb, Sdb, levb, dest[d]))
    np.savez_compressed(f, est=est, draws=draws, dists=np.array(DISTS), B=B, seed=seed, seconds=time.time() - t0,
                        host=platform.node(),
                        versions=f"python {platform.python_version()} numpy {np.__version__} scipy {scipy.__version__}")
    print(f"{scen} rep {r}: est rho/chi/diff {est[:, :3].round(3).tolist()} | {time.time() - t0:.1f} s")


if __name__ == "__main__":
    mode, scen = sys.argv[1], sys.argv[2]
    if mode == "truth":
        truth(scen)
    else:
        rep(scen, int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 200)
