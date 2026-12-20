"""Season-block bootstrap of the California return levels, with the GPD refitted in every draw (18 Dec 2026).

Usage (from the project root): python code/boot_levels.py CHUNK [NCHUNK] [B]
Writes out/boot_levels/chunk_<CHUNK>.npz and skips if it exists (restartable); combine with
python code/boot_levels.py combine  ->  out/boot_levels.npz (draws: B x NY season indices; levels: B x n x len(R_YEARS)).

The levels depend only on the smoke record S (public), not on the routines, so they are computed once here
(on RIS) and reused by code/kappa_level.py --refit for every routine, which only has to recount exceedances.
Draw b resamples the NY seasons with replacement (seed 20261218, all B draws generated up front, so chunks are
independent of how the work is split). The level rule is the one in kappa_level.py: the GPD-fitted r-year level
where it lies above the GPD threshold, else the empirical quantile, both computed on the resampled record.
"""
import sys, time, platform
from pathlib import Path
import numpy as np, pandas as pd, scipy

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "code/sim"))
import sim_lib as L

R_YEARS = (0.1, 0.3, 1.0, 3.0)
OUT = ROOT / "out/boot_levels"
if sys.argv[1] == "combine":
    fs = sorted(OUT.glob("chunk_*.npz")); z = [np.load(f) for f in fs]
    rows = np.concatenate([c["rows"] for c in z]); o = np.argsort(rows)
    np.savez_compressed(ROOT / "out/boot_levels.npz", draws=z[0]["draws_all"], rows=rows[o],
                        levels=np.concatenate([c["levels"] for c in z])[o], r_years=np.array(R_YEARS),
                        seconds=np.array([float(c["seconds"]) for c in z]))
    print(f"combined {len(fs)} chunks, {rows.size} draws"); sys.exit(0)

chunk = int(sys.argv[1]); NCHUNK = int(sys.argv[2]) if len(sys.argv) > 2 else 30
B = int(sys.argv[3]) if len(sys.argv) > 3 else 300
out = OUT / f"chunk_{chunk:03d}.npz"
if out.exists():
    print("exists", out); sys.exit(0)
OUT.mkdir(parents=True, exist_ok=True)
t0 = time.time()
S = np.load(ROOT / "data/S.npy").astype(np.float64); n, T = S.shape
year = pd.to_datetime(np.load(ROOT / "data/dates.npy")).year.to_numpy(); yi = year - year.min()
NY = yi.max() + 1; DPY = T / NY
days = [np.flatnonzero(yi == y) for y in range(NY)]
draws = np.random.default_rng(20261218).integers(0, NY, (B, NY))
rows = np.arange(chunk - 1, B, NCHUNK)                      # chunks are 1-based
lev = np.full((rows.size, n, len(R_YEARS)), np.nan, np.float32)
for k, b in enumerate(rows):
    idx = np.concatenate([days[y] for y in draws[b]])
    for i in range(n):
        x = S[i, idx]; p = L.gpd_fit(x)
        if p is not None:
            lev[k, i] = [L.gpd_quantile(p, 1 / (DPY * r)) if 1 / (DPY * r) < p[3] else np.quantile(x, 1 - 1 / (DPY * r))
                         for r in R_YEARS]
np.savez_compressed(out, rows=rows, levels=lev, draws_all=draws, seconds=time.time() - t0, host=platform.node(),
                    versions=f"python {platform.python_version()} numpy {np.__version__} scipy {scipy.__version__}")
print(f"chunk {chunk}: {rows.size} draws, seconds {time.time() - t0:.1f}")
