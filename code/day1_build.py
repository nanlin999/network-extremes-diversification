"""Day-1 check 5 (coverage) and build the dense tract x day smoke array.

Input : data/smoke_tract_ca_2006_2020.csv.gz  (California rows of Childs et al. 2022,
        smokePM2pt5_predictions_daily_tract_20060101-20201231.csv; only smoke days are listed,
        non-smoke days are 0 by construction, per the dataset README)
        ../smoke-mobility-sim/inputs/tracts.csv (8,057 CA tracts, 2010 vintage, public)
Output: data/S.npy (float32, n_tracts x n_days, all days 2006-01-01..2020-12-31, zeros filled)
        data/dates.npy, data/geoid.npy
        out/day1_coverage.json
"""
import json, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
t0 = time.time()
tr = pd.read_csv(ROOT.parent / "smoke-mobility-sim/inputs/tracts.csv", dtype={"geoid": str})
geoid = tr["geoid"].to_numpy()
idx = {g: k for k, g in enumerate(geoid)}

raw = pd.read_csv(ROOT / "data/smoke_tract_ca_2006_2020.csv.gz", dtype={"GEOID": str, "date": str})
raw["GEOID"] = raw["GEOID"].str.zfill(11)
dates = pd.date_range("2006-01-01", "2020-12-31", freq="D")
d_idx = pd.Series(np.arange(len(dates)), index=dates.strftime("%Y%m%d"))

in_list = raw["GEOID"].isin(idx)
out = {
    "rows_ca": int(len(raw)),
    "n_geoid_in_file": int(raw["GEOID"].nunique()),
    "n_geoid_not_in_tract_list": int(raw.loc[~in_list, "GEOID"].nunique()),
    "n_tracts_in_list_never_smoky": int(len(set(geoid) - set(raw["GEOID"]))),
    "date_min": raw["date"].min(), "date_max": raw["date"].max(),
    "n_missing_pred": int(raw["smokePM_pred"].isna().sum()),
    "n_negative_pred": int((raw["smokePM_pred"] < 0).sum()),
    "min_pred": float(raw["smokePM_pred"].min()),
    "n_zero_pred_on_smoke_day": int((raw["smokePM_pred"] == 0).sum()),
    "n_duplicate_rows": int(raw.duplicated(["GEOID", "date"]).sum()),
}
raw = raw[in_list]
S = np.zeros((len(geoid), len(dates)), dtype=np.float32)
S[raw["GEOID"].map(idx).to_numpy(), d_idx[raw["date"]].to_numpy()] = raw["smokePM_pred"].to_numpy()
neg = S < 0
out["negatives_set_to_zero"] = int(neg.sum())
S[neg] = 0.0

yr = dates.year.to_numpy(); mo = dates.month.to_numpy()
out["share_positive_by_year"] = {int(y): float((S[:, yr == y] > 0).mean()) for y in np.unique(yr)}
out["share_positive_by_month"] = {int(m): float((S[:, mo == m] > 0).mean()) for m in range(1, 13)}
out["p99_by_month"] = {int(m): float(np.quantile(S[:, mo == m][S[:, mo == m] > 0], 0.99)) for m in range(1, 13)}
out["max_value"] = float(S.max())
out["seconds"] = round(time.time() - t0, 1)

np.save(ROOT / "data/S.npy", S)
np.save(ROOT / "data/dates.npy", dates.strftime("%Y-%m-%d").to_numpy().astype("U10"))
np.save(ROOT / "data/geoid.npy", geoid.astype("U11"))
(ROOT / "out").mkdir(exist_ok=True)
json.dump(out, open(ROOT / "out/day1_coverage.json", "w"), indent=1)
print(json.dumps(out, indent=1))
