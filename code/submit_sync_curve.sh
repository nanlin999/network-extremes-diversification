#!/bin/bash
# Synchronization curve with refitted-level intervals: 11 distances, one array task each.
# Done = 11 files out/sync_curve/d<d>km.json (5,10,15,20,30,40,60,80,100,150,200). Tasks skip finished distances.
# Needs data/S.npy, data/dates.npy, data/geoid.npy, data/W_lodes_2019.npz, out/level_lodes_2019_tract.npz,
# out/boot_levels.npz and out/tract_centroids_pop.npz (all public).
# Usage: bash code/submit_sync_curve.sh test  (distance 1 only)  |  bash code/submit_sync_curve.sh full
set -e
cd "${PROJECT_DIR:?set PROJECT_DIR to the project folder on the cluster}"
mkdir -p logs out/sync_curve
if [ "$1" = "test" ]; then sbatch --array=1 --time=00:10:00 code/sync_curve.slurm
else sbatch --array=1-11 code/sync_curve.slurm; fi
