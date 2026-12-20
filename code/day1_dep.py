"""Day-1 check 3: extremal dependence against distance.

Margins: per-tract empirical CDF over all 5,479 days (zeros tie at the bottom; every u used exceeds
the largest zero share, 0.965, so ties do not enter). For pairs in distance bins:
  chi(u)    = P(U_i > u, U_j > u) / (1 - u)
  chibar(u) = 2 log(1 - u) / log P(U_i > u, U_j > u) - 1,  eta = (1 + chibar) / 2
Bin estimates pool joint and marginal counts over the sampled pairs; 95% intervals resample the 15
years (counts are summed by year, so the bootstrap keeps all cross-pair dependence within a year).
Output: out/day1_dep.csv, out/day1_dep.json
"""
import json, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(20261215)
t0 = time.time()
S = np.load(ROOT / "data/S.npy")
year = pd.to_datetime(np.load(ROOT / "data/dates.npy")).year.to_numpy()
uy = np.unique(year); Y = (year[None, :] == uy[:, None])           # 15 x T
tr = pd.read_csv(ROOT.parent / "smoke-mobility-sim/inputs/tracts.csv", dtype={"geoid": str})
n, T = S.shape
lat0 = np.deg2rad(37.0)
xy = np.c_[tr.lon.to_numpy() * 111.32 * np.cos(lat0), tr.lat.to_numpy() * 110.57]
kd = cKDTree(xy)

U = rankdata(S, axis=1, method="max") / (T + 1)                     # ties (zeros) share the top rank
US = [0.97, 0.98, 0.99, 0.995]
EX = {u: U > u for u in US}
BINS = [0, 2.5, 5, 10, 20, 40, 80, 160, 320, 640, 1500]
NPAIR = 3000

pairs = []
for lo, hi in zip(BINS[:-1], BINS[1:]):
    got = set(); tries = 0
    while len(got) < NPAIR and tries < 40 * NPAIR:
        tries += 1
        i = int(rng.integers(n))
        if hi <= 640:
            cand = [j for j in kd.query_ball_point(xy[i], r=hi) if j != i]
            cand = [j for j in cand if np.hypot(*(xy[j] - xy[i])) >= lo]
            if not cand:
                continue
            j = int(rng.choice(cand))
        else:
            j = int(rng.integers(n))
            if not (lo <= np.hypot(*(xy[j] - xy[i])) < hi):
                continue
        got.add((min(i, j), max(i, j)))
    pairs.append((lo, hi, np.array(sorted(got))))

rows, summ = [], {}
for lo, hi, P in pairs:
    i, j = P[:, 0], P[:, 1]
    ident = float(np.mean(np.all(S[i] == S[j], axis=1)))
    rec = {"bin_km": f"{lo}-{hi}", "n_pairs": len(P), "share_identical_series": round(ident, 3)}
    for u in US:
        A = EX[u]
        J = (A[i] & A[j]).astype(np.int32) @ Y.T.astype(np.int32)   # pairs x 15 joint counts by year
        M = (A[i].astype(np.int32) @ Y.T.astype(np.int32) + A[j].astype(np.int32) @ Y.T.astype(np.int32)) / 2
        def est(jy, my):
            pj = jy.sum() / (len(P) * T); pm = my.sum() / (len(P) * T)
            chi = pj / pm if pm > 0 else np.nan
            chibar = 2 * np.log(pm) / np.log(pj) - 1 if pj > 0 else np.nan
            return chi, (1 + chibar) / 2
        Jy, My = J.sum(0), M.sum(0)                               # totals by year
        chi, eta = est(Jy, My)
        bs = np.array([est(Jy[k], My[k]) for k in
                       (rng.integers(0, 15, 15) for _ in range(500))])
        lo95 = np.nanquantile(bs, .025, axis=0); hi95 = np.nanquantile(bs, .975, axis=0)
        tag = str(u).replace("0.", "")
        rec.update({f"chi_{tag}": round(chi, 3), f"chi_{tag}_lo": round(lo95[0], 3), f"chi_{tag}_hi": round(hi95[0], 3),
                    f"eta_{tag}": round(eta, 3), f"eta_{tag}_lo": round(lo95[1], 3), f"eta_{tag}_hi": round(hi95[1], 3)})
    rows.append(rec)

D = pd.DataFrame(rows)
D.to_csv(ROOT / "out/day1_dep.csv", index=False)
summ = {"u_levels": US, "pairs_per_bin": NPAIR, "seconds": round(time.time() - t0, 1),
        "note": "chi uses empirical margins on all days; u > max zero share 0.965"}
json.dump(summ, open(ROOT / "out/day1_dep.json", "w"), indent=1)
pd.set_option("display.width", 250)
print(D[["bin_km", "n_pairs", "share_identical_series"] +
        [c for c in D.columns if c.startswith(("chi_99", "eta_99", "chi_98", "chi_995", "eta_995"))]].to_string(index=False))
print(summ)
