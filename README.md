# tailsync: diversification of spatial extreme risks under network aggregation

Code for "Diversification of spatial extreme risks under network aggregation: potential relief and
synchronization, with application to wildfire smoke exposure" by Nan Lin and Kenan Li (submitted to *Environmetrics*).

People's exposure to a spatial hazard is a time-weighted average of the hazard over the places they spend time,
`E = W S`. The package measures how much this averaging lowers the chance of an extreme exposure day, at each
location's own return level, and splits that relief into a **potential relief** (what the routine would give if the
hazard at the destinations were independent of the hazard at home) and a **synchronization index** (the share of
the potential relief lost because extremes occur together). It also gives the **synchronization curve**, the index
for a single destination at distance d, next to the extremogram.

## Quick start

```python
import tailsync as ts

# S: n x T daily hazard (locations x days), season: length-T season labels (e.g. year), pop: length-n weights
W = ts.routine_from_shares(home_ids, dest_ids, dwell_hours, ids)        # or routine_from_commuting / routine_at_distance
res = ts.tail_diversification(S, W, season, pop=pop, r_years=(1, 3))
print(res.summary)     # kappa_bar, potential_relief, realized_relief, relief_lost, rho_bar, with 95% intervals
```

The return levels and their bootstrap depend on the hazard record only. For several routines, compute them once and
pass them in:

```python
levels = ts.return_levels(S, season, (1, 3))
boot = ts.bootstrap_levels(S, season, (1, 3), B=300, n_jobs=8)          # B x n GPD fits: the slow step
for W in routines:
    res = ts.tail_diversification(S, W, season, pop=pop, r_years=(1, 3), levels=levels, boot=boot)
```

## Building the routine W

`w_ij` is the share of time residents of location `i` spend at location `j`; rows sum to 1 and are indexed like the
rows of `S`.

| Function | Input | Use |
|---|---|---|
| `routine_from_shares(home, dest, share, ids)` | long table of dwell hours, visits or device counts by home and destination | mobility data (the paper's Veraset routine) |
| `routine_from_commuting(home, work, jobs, ids, pop)` | home-to-work job counts and population; 8 h a day, 5 days a week at work | LODES (the paper's public routine) |
| `routine_at_distance(xy_km, home_share, d, K)` | coordinates and home shares | hypothetical routines ("how far is far enough?") |

Locations with no data stay at home (`w_ii = 1`) and are left out of the population means.

## Examples

- `examples/example_synthetic.py` builds W in all three ways for 400 tracts, simulates a smoke-like hazard, and runs
  the analysis and the synchronization curve. It needs no downloads and runs in under a minute.
- `examples/example_california.py` runs the paper's California analysis with LODES routines from the raw
  downloads (Childs et al. smoke data; LODES is downloaded by the script). With `--lodes-year 2019` it reproduces
  the LODES results of the paper exactly: kappa-bar 0.986 (0.957–1.005) and rho-bar 0.918 (0.587–1.022) at the
  1-year level, and the synchronization curve (e.g. 0.853 at 100 km, extremogram 0.553).

## Data (not included; all public except Veraset)

| Data | Source |
|---|---|
| Daily smoke PM2.5 by tract, 2006–2020 | Childs et al. (2022), https://doi.org/10.7910/DVN/DJVMTV |
| LODES7 origin–destination files, California | https://lehd.ces.census.gov/data/#lodes |
| Tract centroids (TIGER/Line) and ACS 2015–2019 population | included as `inputs/tract_centroids_pop.csv` |

The paper also used licensed Veraset mobility data. The licence does not allow sharing the data or quantities
derived from them, so the Veraset results cannot be reproduced here; with access to such data, build the routine with
`routine_from_shares` and run the same function.

## Repository layout

| Folder | Contents |
|---|---|
| `tailsync/` | the package: `levels.py` (GPD return levels, season-block bootstrap), `core.py` (estimators, curve), `routines.py` (W) |
| `examples/` | the two worked examples |
| `inputs/` | tract centroids and population; the **synthetic** routine table used by the simulation |
| `code/sim/` | simulation study of the paper (Section 4), run on a Slurm cluster (`submit_*.sh`, set `PROJECT_DIR`) |
| `code/` | the scripts that produced the paper's numbers, figures and tables (kept for provenance) |

## Methods in brief

Counting estimator at each location's GPD-fitted r-year level (runs-declustered excesses over the 90% quantile of
positive days, run length 3); decoupled benchmark from shifting the destinations' record by whole seasons (default
shifts at 1/5, 2/5, 3/5, 4/5 of the record); population-weighted means; season-block bootstrap with the levels refitted
in every draw, percentile interval widened by `t_{Y-1,.975} sqrt(Y/(Y-1)) / 1.96`. Seasons should have equal length.

## Requirements and licence

Python ≥ 3.10 with numpy, scipy and pandas (`pip install -r requirements.txt`). MIT licence (see `LICENSE`).
