"""Bootstrap calibration for the counting estimator (added 18 Dec 2026).

Usage (from the project root): python code/sim/sim_boot.py SCENARIO REP [B]
Writes sim_out/<scenario>/boot_<REP>.npz and skips if it exists (restartable).

Same seed as code/sim/sim_task.py (20261216 + 1000 * scenario index + REP), so the simulated record and the
point estimate cntg1 / cntgdec1 are identical to the main simulation; the bootstrap uses its own stream
(seed + 7_000_000), so it does not depend on what sim_task.py drew after the simulation.

Why: with the level x_i held at its full-sample value, the season-block intervals covered 72-91% for
kappa-bar. The bootstrap standard error was about right in scenarios b-d but 26% too small in a_regional,
where neighbouring tracts share their record, so errors in the fitted levels are shared across tracts and do
not average out in kappa-bar. This script refits the GPD level of every tract inside every bootstrap draw.

Saved for each replicate: the point estimate (kappa-bar, rho-bar) and B bootstrap draws of both, once with
the level refitted in each draw ("refit") and once with it held fixed ("fixed"), so that any interval
(percentile, basic, normal, t with small-sample inflation) can be computed afterwards in collect_boot.py.
"""
import sys, time, platform
from pathlib import Path
import numpy as np, scipy
import scipy.sparse as sp
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim_lib as L

SHIFTS = (3, 6, 9, 12)
scen, rep = sys.argv[1], int(sys.argv[2])
B = int(sys.argv[3]) if len(sys.argv) > 3 else 200
root = Path.cwd()
out = root / "sim_out" / scen / f"boot_{rep:04d}.npz"
if out.exists():
    print("exists", out); sys.exit(0)
out.parent.mkdir(parents=True, exist_ok=True)
t0 = time.time()
k_sc = list(L.SCEN).index(scen)
seed = 20261216 + 1000 * k_sc + rep
rng = np.random.default_rng(seed)
g, xy, W = L.geometry(root / "inputs")
n = len(g)
S, year = L.simulate(xy, L.SCEN[scen], rng)
T = S.shape[1]; NY = np.unique(year).size; DPY = T // NY
E = W @ S
wii = W.diagonal(); Woff = (W - sp.diags(wii)).tocsr()
D = np.stack([wii[:, None] * S + Woff @ np.roll(S, -DPY * s, axis=1) for s in SHIFTS])   # shifts x n x T
trav = np.diff(W.indptr) >= 2                                                              # tracts that travel
days = np.arange(T).reshape(NY, DPY)


def level(x):
    p = L.gpd_fit(x)
    if p is None:
        return np.nan
    v = L.gpd_quantile(p, 1 / DPY)
    return v if np.isfinite(v) else np.nan


def pop(kap, dec):
    ok = np.isfinite(kap) & np.isfinite(dec)
    kb, db = kap[ok].mean(), dec[ok].mean()
    return kb, (kb - db) / (1 - db)


def estimate(idx, lev):
    """kappa_i and kappa_dec_i counted on the days idx at levels lev (nan where undefined)."""
    Si, Ei, Di = S[:, idx], E[:, idx], D[:, :, idx]
    nS = (Si > lev[:, None]).sum(1).astype(float)
    nE = (Ei > lev[:, None]).sum(1); nD = (Di > lev[None, :, None]).sum(2).mean(0)
    ok = trav & np.isfinite(lev) & (nS > 0)
    kap = np.where(ok, nE / np.where(ok, nS, 1), np.nan); dec = np.where(ok, nD / np.where(ok, nS, 1), np.nan)
    return kap, dec


lev0 = np.array([level(S[i]) if trav[i] else np.nan for i in range(n)])
est = np.array(pop(*estimate(np.arange(T), lev0)))
brng = np.random.default_rng(seed + 7_000_000)
refit, fixed = np.full((B, 2), np.nan), np.full((B, 2), np.nan)
t1 = time.time()
for b in range(B):
    yrs = brng.integers(0, NY, NY); idx = days[yrs].ravel()
    fixed[b] = pop(*estimate(idx, lev0))
    levb = np.array([level(S[i, idx]) if trav[i] else np.nan for i in range(n)])
    refit[b] = pop(*estimate(idx, levb))
np.savez_compressed(out, est=est, refit=refit, fixed=fixed, B=B, seed=seed, seconds=time.time() - t0,
                    seconds_boot=time.time() - t1, host=platform.node(),
                    versions=f"python {platform.python_version()} numpy {np.__version__} scipy {scipy.__version__}")
print(f"{scen} rep {rep}: est {est.round(4)} | sd refit {refit.std(0).round(4)} fixed {fixed.std(0).round(4)} | "
      f"seconds {time.time() - t0:.1f}")
