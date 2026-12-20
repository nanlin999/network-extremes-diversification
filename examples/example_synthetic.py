"""Worked example on synthetic data: build routines W three ways and run the analysis for each.

Runs in a minute or two on a laptop:  python examples/example_synthetic.py   (from the repository root)

Data: 400 California census tracts (public centroids, inputs/tracts.csv), a SYNTHETIC dwell-share table
(inputs/baseline_od.csv, a gravity model; no real mobility data), and a simulated smoke-like hazard with local and
regional extremes (the "local" scenario of the paper's simulation study, 15 seasons of 365 days).
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "code/sim"))
import tailsync as ts
import sim_lib                                # hazard generator of the simulation study


def main():
    pd.set_option("display.width", 200)
    t0 = time.time()

    # ---- 1. Locations ------------------------------------------------------------------------------------------------
    tracts = pd.read_csv(ROOT / "inputs/tracts.csv", dtype={"geoid": str})
    xy_all = ts.lonlat_to_km(tracts.lon, tracts.lat, lat0=37.0)
    centre = ts.lonlat_to_km([-122.25], [38.20], lat0=37.0)[0]
    keep = np.argsort(np.hypot(*(xy_all - centre).T))[:400]
    ids, xy = tracts.geoid.to_numpy()[keep], xy_all[keep]
    pop = np.full(len(ids), 4000.0)              # population weights; use census counts in a real analysis

    # ---- 2. Routines W -----------------------------------------------------------------------------------------------
    # (a) From mobility data: a long table of (home, destination, share). Shares can be dwell hours, visits or device
    #     counts; each home's row is normalized to 1. Destinations outside the study region are dropped.
    od = pd.read_csv(ROOT / "inputs/baseline_od.csv", dtype={"home_geoid": str, "dest_geoid": str})
    W_mob = ts.routine_from_shares(od.home_geoid, od.dest_geoid, od.share, ids)

    # (b) From commuting flows (as with LODES): a table of (home, work, jobs) plus population; residents spend
    #     8 h a day, 5 days a week at work. For illustration we turn the synthetic off-home shares into job counts
    #     (about one job per two residents).
    off = od[od.home_geoid != od.dest_geoid]
    jobs = off.assign(jobs=np.round(off.share / off.groupby("home_geoid").share.transform("sum") * 2000))
    W_com = ts.routine_from_commuting(jobs.home_geoid, jobs.dest_geoid, jobs.jobs, ids, pop)

    # (c) A hypothetical routine: keep the home shares of (a) and send all time away from home to 20 places 25 km away.
    W_25 = ts.routine_at_distance(xy, W_mob.diagonal(), d=25, K=20, pop=pop, seed=1)

    for name, W in [("mobility shares", W_mob), ("commuting", W_com), ("25 km away", W_25)]:
        ts.check_routine(W)
        print(f"{name:16s} median home share {np.median(W.diagonal()):.3f}, "
              f"median destinations {np.median(np.diff(W.indptr)) - 1:.0f}")

    # ---- 3. Hazard record S (n locations x T days) and season labels ----------------------------------------------------
    S, season = sim_lib.simulate(xy, sim_lib.SCEN["b_local"], np.random.default_rng(7))
    print(f"S: {S.shape[0]} locations x {S.shape[1]} days in {np.unique(season).size} seasons")

    # ---- 4. Return levels and their season-block bootstrap (depend on S only: compute once, reuse for every W) ---------
    r_years = (1.0, 3.0)
    levels = ts.return_levels(S, season, r_years)
    boot = ts.bootstrap_levels(S, season, r_years, B=100, n_jobs=4)       # use B = 300 or more for a paper

    # ---- 5. Potential relief, realized relief and synchronization under each routine --------------------------------
    cols = ["r_years", "realized_relief", "potential_relief", "rho_bar", "rho_bar_lo", "rho_bar_hi",
            "relief_lost", "relief_lost_lo", "relief_lost_hi"]
    for name, W in [("mobility shares", W_mob), ("commuting", W_com), ("25 km away", W_25)]:
        res = ts.tail_diversification(S, W, season, pop=pop, r_years=r_years, levels=levels, boot=boot)
        print(f"\n{name}\n" + res.summary[cols].round(3).to_string(index=False))

    # Location-level estimates (noisy: each location crosses its r-year level about Y / r times)
    print("\nlocation kappa at the 1-year level, 10/50/90%:",
          np.nanquantile(res.location["kappa"][:, 0], [.1, .5, .9]).round(3))

    # ---- 6. Synchronization curve and extremogram ---------------------------------------------------------------------
    curve = ts.synchronization_curve(S, season, xy, W_mob.diagonal(), distances=[5, 10, 20, 40], pop=pop,
                                     r_years=(1.0,), levels=levels[:, :1],
                                     boot=ts.BootLevels(boot.draws, boot.levels[:, :, :1], (1.0,)))
    print("\nsynchronization curve\n" + curve[["distance_km", "rho_bar", "rho_bar_lo", "rho_bar_hi", "chi_bar",
                                              "rho_minus_chi", "rho_minus_chi_lo", "rho_minus_chi_hi"]].round(3)
          .to_string(index=False))
    print(f"\nseconds: {time.time() - t0:.0f}")


if __name__ == "__main__":      # needed for n_jobs > 1 (process pool)
    main()
