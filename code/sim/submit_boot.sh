#!/bin/bash
# Bootstrap calibration (refit levels in each draw): 4 scenarios x 200 replicates = 800 tasks in 200 pack jobs
# (4 tasks each). Done = 800 files sim_out/<scenario>/boot_*.npz (200 per scenario).
# Usage: bash code/sim/submit_boot.sh test   (rep 1 of each scenario, 4 jobs)  |  bash code/sim/submit_boot.sh full
set -e
cd "${PROJECT_DIR:?set PROJECT_DIR to the project folder on the cluster}"
mkdir -p logs sim_out
python3 - "$1" <<'PY'
import sys
reps = 1 if sys.argv[1] == "test" else 200
scen = ["a_regional", "b_local", "c_hetero", "d_mixed"]
open("code/sim/boot_tasks.txt", "w").write("".join(f"{s} {r}\n" for r in range(1, reps + 1) for s in scen))
PY
if [ "$1" = "test" ]; then sbatch --export=ALL,NPACK=4 --array=1-4 --time=00:20:00 code/sim/sim_boot.slurm
else sbatch --export=ALL,NPACK=200 --array=1-200 code/sim/sim_boot.slurm; fi
