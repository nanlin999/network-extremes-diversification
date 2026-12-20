"""Monthly background (non-smoke) PM2.5 for every California tract, for the total-PM2.5 robustness check.

Source: monthly total PM2.5 surface V6NA01 (CNN-based, 0.01 deg, North America; Randall Martin's group,
Atmospheric Composition Analysis Group, WashU), local copy at
~/Documents/Research/PM2_5/Account for model prediction error/PM25_mean_total/<year>/V6NA01.CNNPM25.PM25.<yyyymm>-<yyyymm>.nc
Method: total_jm = grid cell containing the tract centroid (nanmean of the 5x5 block if that cell is missing);
background_jm = max(total_jm - mean_{t in m} S_jt, 0), with S the Childs et al. smoke PM2.5 (data/S.npy).
Output: data/bg_monthly.npz (geoid, ym, total, smoke_mean, background; n x 180)."""
from pathlib import Path
import time
import numpy as np, pandas as pd, h5py

ROOT = Path(__file__).resolve().parents[1]
SRC = Path.home() / "Documents/Research/PM2_5/Account for model prediction error/PM25_mean_total"
t0 = time.time()
geoid = np.load(ROOT / "data/geoid.npy")
tr = pd.read_csv(ROOT / "inputs/tracts.csv", dtype={"geoid": str}).set_index("geoid").reindex(geoid)
assert tr.lat.notna().all()
S = np.load(ROOT / "data/S.npy", mmap_mode="r")
dates = pd.to_datetime(np.load(ROOT / "data/dates.npy"))
ym_day = (dates.year * 100 + dates.month).to_numpy()
yms = np.unique(ym_day)
total = np.full((len(geoid), len(yms)), np.nan)
for k, ym in enumerate(yms):
    f = SRC / str(ym // 100) / f"V6NA01.CNNPM25.PM25.{ym}-{ym}.nc"
    with h5py.File(f) as h:
        lat, lon = h["lat"][:], h["lon"][:]
        r = np.abs(lat[:, None] - tr.lat.to_numpy()[None]).argmin(0) if k == 0 else r
        c = np.abs(lon[:, None] - tr.lon.to_numpy()[None]).argmin(0) if k == 0 else c
        r0, r1, c0, c1 = r.min() - 3, r.max() + 4, c.min() - 3, c.max() + 4
        G = h["PM25"][r0:r1, c0:c1].astype(float)
    v = G[r - r0, c - c0]
    for i in np.where(np.isnan(v))[0]:
        v[i] = np.nanmean(G[r[i] - r0 - 2:r[i] - r0 + 3, c[i] - c0 - 2:c[i] - c0 + 3])
    total[:, k] = v
smoke_mean = np.stack([np.asarray(S[:, ym_day == ym]).mean(1) for ym in yms], 1)
bg = np.maximum(total - smoke_mean, 0)
np.savez_compressed(ROOT / "data/bg_monthly.npz", geoid=geoid, ym=yms, total=total, smoke_mean=smoke_mean,
                    background=bg)
print("months", len(yms), "missing", int(np.isnan(total).sum()), "seconds", round(time.time() - t0, 1))
print("total median/p10/p90", np.nanpercentile(total, [50, 10, 90]).round(2))
print("background median/p10/p90", np.nanpercentile(bg, [50, 10, 90]).round(2),
      "share clipped at 0", round(float((total - smoke_mean < 0).mean()), 4))
print("tract mean background p10/p50/p90", np.nanpercentile(bg.mean(1), [10, 50, 90]).round(2))
