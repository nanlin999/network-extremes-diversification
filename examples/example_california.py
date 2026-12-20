"""The California analysis of the paper with public routines (LODES), from the raw downloads.

Usage (from the repository root):
    python examples/example_california.py --smoke SMOKE_CSV [--pop POP_CSV] [--lodes-year 2019] [--B 300] [--n-jobs 8]

SMOKE_CSV : Childs et al. (2022) daily tract smoke PM2.5, https://doi.org/10.7910/DVN/DJVMTV
            (smokePM2pt5_predictions_daily_tract_20060101-20201231.csv, gzipped or not; columns GEOID, date,
            smokePM_pred; only smoke days are listed, all other days are 0).
POP_CSV   : optional tract population (columns geoid, pop); default inputs/tract_centroids_pop.csv, which holds
            ACS 2015-2019 5-year population and area-weighted polygon centroids (km, TIGER/Line) of every tract.
LODES7    : downloaded here from https://lehd.ces.census.gov/data/lodes/LODES7/ca/od/ (2010 census blocks, so
            block GEOID[:11] is the 2010 tract of the smoke data).
Tracts    : the 8,057 California tracts (2010 vintage) of inputs/tract_centroids_pop.csv.

The bootstrap of the return levels (B x 8,057 GPD fits) is the slow step: about an hour on 8 cores for B = 300.
It depends on the smoke record only, so it is saved to work/boot_levels.npz and reused for every routine.
"""
import argparse
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import tailsync as ts


def smoke_record(path, ids):
    """n x T smoke array for the tracts in `ids`, all days of 2006-2020 (days not listed are 0)."""
    raw = pd.read_csv(path, dtype={"GEOID": str, "date": str}, usecols=["GEOID", "date", "smokePM_pred"])
    raw["GEOID"] = raw.GEOID.str.zfill(11)
    raw = raw[raw.GEOID.isin(set(ids))]
    dates = pd.date_range("2006-01-01", "2020-12-31", freq="D")
    col = pd.Series(np.arange(len(dates)), index=dates.strftime("%Y%m%d"))
    row = pd.Series(np.arange(len(ids)), index=ids)
    S = np.zeros((len(ids), len(dates)), np.float32)
    S[row[raw.GEOID].to_numpy(), col[raw.date].to_numpy()] = raw.smokePM_pred.to_numpy()
    return np.maximum(S, 0), dates.year.to_numpy()


def lodes_tract_flows(year, workdir):
    """LODES7 California origin-destination job counts aggregated to (home tract, work tract)."""
    out = workdir / f"lodes7_ca_tractod_{year}.csv.gz"
    if not out.exists():
        raw = workdir / f"ca_od_main_JT00_{year}.csv.gz"
        if not raw.exists():
            urllib.request.urlretrieve(f"https://lehd.ces.census.gov/data/lodes/LODES7/ca/od/ca_od_main_JT00_{year}.csv.gz", raw)
        d = pd.read_csv(raw, usecols=["w_geocode", "h_geocode", "S000"], dtype={"w_geocode": str, "h_geocode": str})
        d["h_tract"], d["w_tract"] = d.h_geocode.str.zfill(15).str[:11], d.w_geocode.str.zfill(15).str[:11]
        d.groupby(["h_tract", "w_tract"], as_index=False).S000.sum().rename(columns={"S000": "jobs"}).to_csv(out, index=False)
    return pd.read_csv(out, dtype={"h_tract": str, "w_tract": str})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", required=True); ap.add_argument("--pop", default=None)
    ap.add_argument("--lodes-year", type=int, default=2019); ap.add_argument("--B", type=int, default=300)
    ap.add_argument("--n-jobs", type=int, default=1); ap.add_argument("--workdir", default="work")
    ap.add_argument("--curve", default="5,10,20,40,60,100,150,200", help="distances (km) for the curve; '' to skip")
    a = ap.parse_args()
    work = Path(a.workdir); work.mkdir(exist_ok=True)

    tracts = pd.read_csv(ROOT / "inputs/tract_centroids_pop.csv", dtype={"geoid": str})
    ids = tracts.geoid.to_numpy()
    xy = tracts[["x_km", "y_km"]].to_numpy()
    popfile = pd.read_csv(a.pop, dtype={"geoid": str}) if a.pop else tracts
    pop = popfile.set_index("geoid")["pop"].reindex(ids).fillna(0).to_numpy(float)
    S, season = smoke_record(a.smoke, ids)

    # Routine from commuting flows: 8 h a day, 5 days a week at work, employment rate = resident jobs / population
    od = lodes_tract_flows(a.lodes_year, work)
    W = ts.routine_from_commuting(od.h_tract, od.w_tract, od.jobs, ids, pop)
    # A routine from mobility data would instead be: ts.routine_from_shares(home_ids, dest_ids, dwell_hours, ids)

    r_years = (1.0, 3.0)
    levels = ts.return_levels(S, season, r_years)
    bpath = work / "boot_levels.npz"
    if bpath.exists():
        boot = ts.BootLevels.load(bpath, r_years)
    else:
        boot = ts.bootstrap_levels(S, season, r_years, B=a.B, n_jobs=a.n_jobs); boot.save(bpath)

    res = ts.tail_diversification(S, W, season, pop=pop, r_years=r_years, levels=levels, boot=boot)
    pd.set_option("display.width", 200)
    print(res.summary.round(4).T.to_string())
    res.summary.to_csv(work / f"summary_lodes_{a.lodes_year}.csv", index=False)

    if a.curve:
        curve = ts.synchronization_curve(S, season, xy, W.diagonal(), [float(d) for d in a.curve.split(",")],
                                         pop=pop, r_years=(1.0,), levels=levels[:, :1],
                                         boot=ts.BootLevels(boot.draws, boot.levels[:, :, :1], (1.0,)))
        print(curve.round(4).to_string(index=False))
        curve.to_csv(work / "synchronization_curve.csv", index=False)


if __name__ == "__main__":
    main()
