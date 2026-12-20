"""One task: download LODES7 CA OD main JT00 for one year and aggregate to 2010 home tract x work tract.

Usage (from the RIS project folder): python3 -c 'import runpy,sys; sys.argv=["x","2006"]; runpy.run_path("code/lodes_task.py")'
Writes data/lodes/lodes7_ca_tractod_<year>.csv.gz (h_tract, w_tract, jobs) and skips if it exists.
Public data (US Census LEHD LODES7, 2010 census blocks; block GEOID[:11] = 2010 tract).
"""
import sys, time, os, platform, json, urllib.request
from pathlib import Path
import pandas as pd

year = int(sys.argv[1])
root = Path(os.environ.get("SLURM_SUBMIT_DIR", "."))
out = root / f"data/lodes/lodes7_ca_tractod_{year}.csv.gz"
if out.exists():
    print("exists, skipping", out); sys.exit(0)
out.parent.mkdir(parents=True, exist_ok=True)
t0 = time.time()
url = f"https://lehd.ces.census.gov/data/lodes/LODES7/ca/od/ca_od_main_JT00_{year}.csv.gz"
raw = root / f"data/lodes/raw_ca_od_main_JT00_{year}.csv.gz"
if not raw.exists():
    urllib.request.urlretrieve(url, raw)
d = pd.read_csv(raw, usecols=["w_geocode", "h_geocode", "S000"], dtype={"w_geocode": str, "h_geocode": str})
d["h_tract"] = d.h_geocode.str.zfill(15).str[:11]
d["w_tract"] = d.w_geocode.str.zfill(15).str[:11]
g = d.groupby(["h_tract", "w_tract"], as_index=False)["S000"].sum().rename(columns={"S000": "jobs"})
tmp = out.with_suffix(".tmp.gz"); g.to_csv(tmp, index=False); tmp.rename(out)
meta = {"year": year, "url": url, "raw_bytes": raw.stat().st_size, "block_pairs": int(len(d)),
        "tract_pairs": int(len(g)), "jobs": int(g.jobs.sum()), "seconds": round(time.time() - t0, 1),
        "host": platform.node(), "python": platform.python_version(), "pandas": pd.__version__}
(root / f"data/lodes/meta_{year}.json").write_text(json.dumps(meta, indent=1))
print(meta)
