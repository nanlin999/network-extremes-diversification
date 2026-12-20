"""Sensitivity benchmarks for the first-pass kappa (Veraset week routine; output is licence-restricted).

1. Decoupled: destination smoke is taken from a different year (circular shift of the off-home part by
   k*365 days, k = 3, 5, 7), which keeps every margin and the dependence among destinations but breaks the
   link between home and destination days. This shows how much relief the same routine would give if
   destination extremes were not simultaneous with home extremes, i.e. whether the estimator could detect
   relief at all.
2. Far-only: off-home time restricted to destinations more than D km away (D = 25, 50, 100), renormalised,
   with the home share kept. Shows whether kappa ~ 1 is driven by short trips within one smoke grid cell.
3. Scaled: off-home share multiplied so the home share is 0.80 and 0.60 (pre-COVID-style and extreme).
Output: restricted/kappa_benchmark.json
"""
import json, time
from pathlib import Path
import numpy as np, pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
t0 = time.time()
S = np.load(ROOT / "data/S.npy"); T = S.shape[1]
geoid = np.load(ROOT / "data/geoid.npy"); n = geoid.size
acs = pd.read_parquet(ROOT.parent / "human-fire/data/processed/acs_tract_ca.parquet", columns=["geoid", "total_pop"])
pop = acs.set_index("geoid").total_pop.reindex(geoid).fillna(0).to_numpy().astype(float)
W = sp.load_npz(ROOT / "restricted/W_veraset_week.npz").tocsr()
d = W.diagonal(); Off = (W - sp.diags(d)).tocsr()
tr = pd.read_csv(ROOT.parent / "smoke-mobility-sim/inputs/tracts.csv", dtype={"geoid": str})
lat0 = np.deg2rad(37.0)
xy = np.c_[tr.lon.to_numpy() * 111.32 * np.cos(lat0), tr.lat.to_numpy() * 110.57]
PS = [0.02, 0.01, 0.005, 0.002, 0.001]
X = {p: np.quantile(S, 1 - p, axis=1).astype(np.float32) for p in PS}


def kappa(E):
    return {f"p={p}": round(float((pop @ (E > X[p][:, None]).sum(1)) / (pop @ (S > X[p][:, None]).sum(1))), 4) for p in PS}


home = d[:, None] * S
out = {"coupled": kappa(home + Off @ S)}
OS = Off @ S
for k in (3, 5, 7):
    out[f"decoupled_shift{k}y"] = kappa(home + np.roll(OS, k * 365, axis=1))

O = Off.tocoo(); dist = np.hypot(*(xy[O.row] - xy[O.col]).T)
for D in (25, 50, 100):
    keep = dist > D
    F = sp.csr_matrix((O.data[keep], (O.row[keep], O.col[keep])), shape=(n, n))
    fs = np.asarray(F.sum(1)).ravel()
    scale = np.divide(1 - d, fs, out=np.zeros(n), where=fs > 0)
    dd = np.where(fs > 0, d, 1.0)
    out[f"far_only_gt{D}km"] = kappa(dd[:, None] * S + (sp.diags(scale) @ F) @ S)

for h in (0.80, 0.60):
    s = (1 - h) / np.maximum(1 - d, 1e-12)
    out[f"scaled_home{h}"] = kappa(h * S + (sp.diags(s) @ Off) @ S)
out["seconds"] = round(time.time() - t0, 1)
json.dump(out, open(ROOT / "restricted/kappa_benchmark.json", "w"), indent=1)
for k, v in out.items():
    print(k, v)
