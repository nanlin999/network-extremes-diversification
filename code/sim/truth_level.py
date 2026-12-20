"""Finite-level truth for the simulation study: kappa_i(x) and rho_i(x) at fixed return levels of S_i.

Estimand (decided 15 Dec 2026): for return period r years, x_i(r) is the level with P(S_it > x) = 1/(365 r)
per day, and
    kappa_i(x)     = P(E_it > x) / P(S_it > x),                   E = W S
    kappa_dec_i(x) = P(Edec_it > x) / P(S_it > x),                Edec_i = w_ii S_i + sum_{j!=i} w_ij S'_j
                     with S' an independent copy of the field (the "decoupled" benchmark of the data analysis)
    rho_i(x)       = (kappa_i(x) - kappa_dec_i(x)) / (1 - kappa_dec_i(x))

Two passes, run from the project root:
  python code/sim/truth_level.py levels SCENARIO          one task: 10,000 years -> sim_out/levels/<scen>.npz
  python code/sim/truth_level.py count SCENARIO CHUNK      1,000 years -> sim_out/tcount/<scen>/c_<CHUNK>.npz
  python code/sim/truth_level.py merge                     -> sim_out/truth_level_<scen>.npz for all scenarios
Records are simulated in 100-year blocks (memory about 2 GB). In the count pass, the independent copy S' for
block b is block b+1 of the same chunk (cyclic); blocks are independent, so the pairing is valid.
Levels for r >= 1 come from all 10,000 years; for r < 1 from the first 1,000 years (enough exceedances).
Each task skips itself if its output exists (restartable).
"""
import sys, time, platform
from pathlib import Path
import numpy as np
import scipy.sparse as sp
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim_lib as L

R_YEARS = np.array([0.1, 0.3, 1.0, 3.0, 10.0])      # return periods (years)
BLOCK, Y_LEV, Y_LEV_SHORT, Y_CHUNK = 100, 10_000, 1_000, 1_000
KEEP = 12_000                                        # top values kept per tract (>= max exceedance count needed)
root = Path.cwd(); out = root / "sim_out"


def blocks(sc, xy, rng, nblock, Lc):
    L.T_YEARS = BLOCK
    for _ in range(nblock):
        S, _ = L.simulate(xy, sc, rng, L=Lc)
        yield S


def top_merge(top, S):
    X = np.concatenate([top, S.astype(np.float32)], 1) if top is not None else S.astype(np.float32)
    if X.shape[1] <= KEEP:
        return X
    return np.partition(X, X.shape[1] - KEEP, axis=1)[:, -KEEP:]


def levels(scen):
    f = out / "levels" / f"{scen}.npz"
    if f.exists():
        print("exists", f); return
    f.parent.mkdir(parents=True, exist_ok=True); t0 = time.time()
    k = list(L.SCEN).index(scen); rng = np.random.default_rng(777_000 + k)
    g, xy, W = L.geometry(root / "inputs"); sc = L.SCEN[scen]; Lc = L.chol_field(xy, sc["lam_km"], sc["sigma"])
    top_all = top_short = None
    for b, S in enumerate(blocks(sc, xy, rng, Y_LEV // BLOCK, Lc)):
        top_all = top_merge(top_all, S)
        if b < Y_LEV_SHORT // BLOCK:
            top_short = top_merge(top_short, S)
    lev = np.zeros((len(xy), R_YEARS.size))
    for m, r in enumerate(R_YEARS):
        yrs = Y_LEV if r >= 1 else Y_LEV_SHORT
        top = top_all if r >= 1 else top_short
        nexc = int(round(yrs / r)); assert nexc < KEEP
        srt = np.sort(top, 1)[:, ::-1]
        lev[:, m] = srt[:, nexc]                    # (nexc+1)-th largest: exactly nexc values exceed it
    np.savez(f, levels=lev, r_years=R_YEARS, seconds=time.time() - t0, host=platform.node(),
             versions=f"python {platform.python_version()} numpy {np.__version__}")
    print(f"{scen} levels done {time.time() - t0:.0f}s; median levels by r: {np.round(np.median(lev, 0), 2)}")


def count(scen, chunk):
    f = out / "tcount" / scen / f"c_{chunk:04d}.npz"
    if f.exists():
        print("exists", f); return
    f.parent.mkdir(parents=True, exist_ok=True); t0 = time.time()
    k = list(L.SCEN).index(scen); rng = np.random.default_rng([20261215, k, chunk])
    g, xy, W = L.geometry(root / "inputs"); sc = L.SCEN[scen]; Lc = L.chol_field(xy, sc["lam_km"], sc["sigma"])
    lev = np.load(out / "levels" / f"{scen}.npz")["levels"]               # n x R
    wii = W.diagonal(); Woff = (W - sp.diags(wii)).tocsr()
    nb = Y_CHUNK // BLOCK
    gen = blocks(sc, xy, rng, nb, Lc)
    first = prev = next(gen).astype(np.float32)                         # keep 3 blocks at most in memory
    nS = np.zeros(lev.shape); nE = np.zeros(lev.shape); nD = np.zeros(lev.shape)

    def add(S, Sp):
        E = W @ S; D = wii[:, None] * S + Woff @ Sp
        for m in range(lev.shape[1]):
            x = lev[:, m:m + 1].astype(np.float32)
            nS[:, m] += (S > x).sum(1); nE[:, m] += (E > x).sum(1); nD[:, m] += (D > x).sum(1)

    for S in gen:
        S = S.astype(np.float32); add(prev, S); prev = S
    add(prev, first)                                                     # last block pairs with the first
    np.savez(f, nS=nS, nE=nE, nD=nD, years=Y_CHUNK, seconds=time.time() - t0, host=platform.node())
    print(f"{scen} chunk {chunk} done {time.time() - t0:.0f}s")


def merge():
    g, xy, W = L.geometry(root / "inputs")
    home = np.diff(W.indptr) < 2                                          # stays at home: kappa = 1 trivially
    for scen in L.SCEN:
        fs = sorted((out / "tcount" / scen).glob("c_*.npz"))
        if not fs:
            continue
        nS = sum(np.load(p)["nS"] for p in fs); nE = sum(np.load(p)["nE"] for p in fs)
        nD = sum(np.load(p)["nD"] for p in fs)
        with np.errstate(invalid="ignore", divide="ignore"):
            kap = nE / nS; kd = nD / nS; rho = (kap - kd) / (1 - kd)
        for a in (kap, kd, rho):
            a[home] = np.nan
        ok = ~home
        kb, db = kap[ok].mean(0), kd[ok].mean(0)
        np.savez(out / f"truth_level_{scen}.npz", kappa=kap, kappa_dec=kd, rho=rho, nS=nS,
                 r_years=R_YEARS, years=len(fs) * Y_CHUNK, kappa_bar=kb, kappa_dec_bar=db,
                 rho_bar=(kb - db) / (1 - db))
        print(scen, f"{len(fs) * Y_CHUNK} years; r:", R_YEARS, "\n  kappa_bar", np.round(kb, 4),
              "\n  rho_bar  ", np.round((kb - db) / (1 - db), 3),
              "\n  min S-exceedances per tract", nS[ok].min(0).astype(int))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "levels":
        levels(sys.argv[2])
    elif mode == "count":
        count(sys.argv[2], int(sys.argv[3]))
    else:
        merge()
