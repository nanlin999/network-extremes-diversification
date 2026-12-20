#!/bin/bash
# LODES7 CA OD for 2006-2019: task k = year 2005+k. Done = 14 files data/lodes/lodes7_ca_tractod_*.csv.gz.
# Usage: bash code/submit_lodes.sh test   (2006 only)   |   bash code/submit_lodes.sh full   (2006-2019)
set -e
cd "${PROJECT_DIR:?set PROJECT_DIR to the project folder on the cluster}"
mkdir -p logs data/lodes
if [ "$1" = "test" ]; then sbatch --array=1 code/lodes.slurm; else sbatch --array=1-14%5 code/lodes.slurm; fi
