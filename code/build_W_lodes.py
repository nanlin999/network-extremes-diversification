"""Build public, year-varying travel matrices W_y from LODES7 (2006-2019) home->work job flows.

Time model (brief section 8): residents of tract i spend f = (8/24)*(5/7) of their time at work, if employed.
With r_i = jobs held by residents of i / population of i (ACS 2015-2019, capped at 1) and
c_ij = share of i's resident jobs located in tract j:
    w_ij = f * r_i * c_ij            (j != i)
    w_ii = 1 - f * r_i * (1 - c_ii)
Only work trips are represented; jobs are counted, not workers (multiple jobs count more than once).
2020 has no LODES7 file; the 2019 matrix is used for 2020.
Public data only. Output: data/W_lodes.npz-style files data/W_lodes_<year>.npz, out/W_lodes_summary.json
"""
import json, time
from pathlib import Path
import numpy as np, pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
F_WORK = (8 / 24) * (5 / 7)
t0 = time.time()
geoid = np.load(ROOT / "data/geoid.npy"); n = geoid.size
idx = pd.Series(np.arange(n), index=geoid)
acs = pd.read_parquet(ROOT.parent / "human-fire/data/processed/acs_tract_ca.parquet", columns=["geoid", "total_pop"])
pop = acs.set_index("geoid").total_pop.reindex(geoid).fillna(0).to_numpy().astype(float)
lat0 = np.deg2rad(37.0)
tr = pd.read_csv(ROOT.parent / "smoke-mobility-sim/inputs/tracts.csv", dtype={"geoid": str})
xy = np.c_[tr.lon.to_numpy() * 111.32 * np.cos(lat0), tr.lat.to_numpy() * 110.57]

summ = {"f_work": F_WORK}
for year in range(2006, 2020):
    d = pd.read_csv(ROOT / f"data/lodes/lodes7_ca_tractod_{year}.csv.gz", dtype={"h_tract": str, "w_tract": str})
    d["i"] = idx.reindex(d.h_tract).to_numpy(); d["j"] = idx.reindex(d.w_tract).to_numpy()
    unmatched = d[["i", "j"]].isna().any(axis=1)
    d = d[~unmatched].astype({"i": int, "j": int})
    J = sp.csr_matrix((d.jobs.to_numpy(float), (d.i.to_numpy(), d.j.to_numpy())), shape=(n, n))
    jobs_res = np.asarray(J.sum(1)).ravel()
    r = np.minimum(np.divide(jobs_res, pop, out=np.zeros(n), where=pop > 0), 1.0)
    C = sp.diags(np.divide(1, jobs_res, out=np.zeros(n), where=jobs_res > 0)) @ J
    off = (C - sp.diags(C.diagonal())).tocsr()
    W = sp.diags(F_WORK * r) @ off
    W = (W + sp.diags(1 - np.asarray(W.sum(1)).ravel())).tocsr()
    sp.save_npz(ROOT / f"data/W_lodes_{year}.npz", W)
    O = (W - sp.diags(W.diagonal())).tocoo()
    dist = np.hypot(*(xy[O.row] - xy[O.col]).T)
    summ[str(year)] = {
        "jobs_in_state": int(d.jobs.sum()), "rows_unmatched_tract": int(unmatched.sum()),
        "employment_rate_p50": round(float(np.median(r[pop > 0])), 3),
        "share_r_capped": round(float((jobs_res > pop)[pop > 0].mean()), 4),
        "home_share_p10_p50_p90": [round(float(v), 3) for v in np.quantile(W.diagonal(), [.1, .5, .9])],
        "share_offhome_time_within": {f"{k}km": round(float((O.data * (dist <= k)).sum() / O.data.sum()), 3)
                                      for k in (10, 25, 50, 100)},
        "destinations_per_row_p50": int(np.median(np.diff(W.indptr))),
        "row_sum_max_abs_error": float(np.abs(np.asarray(W.sum(1)).ravel() - 1).max())}
summ["seconds"] = round(time.time() - t0, 1)
json.dump(summ, open(ROOT / "out/W_lodes_summary.json", "w"), indent=1)
for y in ("2006", "2012", "2019"):
    print(y, summ[y])
print("seconds", summ["seconds"])
