# Diversification of spatial extreme risks under network aggregation

Code for the paper "Diversification of spatial extreme risks under network aggregation: potential relief and
synchronization, with application to wildfire smoke exposure" by Nan Lin and Kenan Li (submitted to *Environmetrics*).

The paper measures how much averaging a spatial hazard over a routine (exposure = time-weighted average of the hazard
over the places people spend time) lowers the chance of an extreme exposure day. The relief factors into a
*potential relief* and a *synchronization index*; the *synchronization curve* traces the index against the distance
to a destination.

## Contents

| Folder | What it holds |
|---|---|
| `code/sim/` | Simulation study (Section 4). Uses synthetic routines only. |
| `code/` | Application to California smoke with public LODES routines (Section 5), figures and tables. |
| `inputs/` | Public tract centroids (`tracts.csv`) and the **synthetic** gravity-model routine (`baseline_od.csv`) used by the simulation. |

The application also used licensed Veraset mobility data. The licence does not allow sharing the data or quantities
derived from them, so the scripts that build the Veraset routine are not included, and results for that routine
cannot be reproduced from this repository. Every script runs with the LODES routines.

## Data (not included; all public)

| Data | Source | Used by |
|---|---|---|
| Daily smoke PM2.5 by tract, 2006–2020 | Childs et al. (2022), https://doi.org/10.7910/DVN/DJVMTV | `code/day1_build.py` → `data/S.npy` |
| LODES7 origin–destination files, California | https://lehd.ces.census.gov/data/#lodes | `code/lodes_task.py`, `code/build_W_lodes.py` → `data/W_lodes_<year>.npz` |
| ACS 2015–2019 tract population; TIGER/Line tract boundaries | U.S. Census Bureau | read from `../human-fire/data/processed/` (`acs_tract_ca.parquet`, `tracts_ca.geojson`) |

Some scripts read these files from sibling folders (`../human-fire/...`, `../smoke-mobility-sim/inputs/tracts.csv`);
edit the paths at the top of a script, or place the files there.

## Running

Python 3.13 with numpy 2.x, scipy 1.18, pandas 3.x, matplotlib 3.11 (`pip install -r requirements.txt`).

- Simulation: `code/sim/submit_truth.sh`, `code/sim/submit_sim.sh`, `code/sim/submit_boot.sh` and
  `code/sim/submit_curve.sh` submit Slurm arrays (set `PROJECT_DIR` to the project folder; the `.slurm` files hold
  cluster-specific account and partition settings). `collect_*.py` summarize the replicates.
- Application: `code/day1_build.py`, then `code/kappa_level.py lodes_2019 --refit` (after `code/boot_levels.py`),
  `code/distance_routines.py` (hypothetical routines; `--K 1` for the synchronization curve),
  `code/make_tables.py` and `code/make_figs.py`.

Seeds are fixed in each script.

## Licence

MIT (see `LICENSE`).
