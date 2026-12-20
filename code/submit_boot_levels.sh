#!/bin/bash
# California level bootstrap: 300 draws in 60 chunks. Done = 60 files out/boot_levels/chunk_*.npz; then run
# "python3 code/boot_levels.py combine" to write out/boot_levels.npz.
# Usage: bash code/submit_boot_levels.sh test  (chunk 1 only)  |  bash code/submit_boot_levels.sh full
set -e
cd "${PROJECT_DIR:?set PROJECT_DIR to the project folder on the cluster}"
mkdir -p logs out/boot_levels
if [ "$1" = "test" ]; then sbatch --array=1 --time=00:15:00 code/boot_levels.slurm
else sbatch --array=1-60 code/boot_levels.slurm; fi
