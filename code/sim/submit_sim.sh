#!/bin/bash
# Simulation study: 4 scenarios x 200 replicates = 800 tasks in 40 pack jobs (about 20 tasks each).
# Done = 800 files sim_out/<scenario>/rep_*.npz (200 per scenario). Finite-level truth: sim_out/truth_level_*.npz
# from code/sim/submit_truth.sh; limit truth sim_out/truth_*.npz from code/sim/make_truth.py (for comparison).
# Usage: bash code/sim/submit_sim.sh test   (2 reps per scenario, 4 jobs)  |  bash code/sim/submit_sim.sh full
set -e
cd "${PROJECT_DIR:?set PROJECT_DIR to the project folder on the cluster}"
mkdir -p logs sim_out
python3 - "$1" <<'PY'
import sys
reps = 2 if sys.argv[1] == "test" else 200
scen = ["a_regional", "b_local", "c_hetero", "d_mixed"]
open("code/sim/tasks.txt", "w").write("".join(f"{s} {r}\n" for r in range(1, reps + 1) for s in scen))
PY
if [ "$1" = "test" ]; then NPACK=4 sbatch --export=ALL,NPACK=4 --array=1-4 --time=00:10:00 code/sim/sim.slurm
else sbatch --export=ALL,NPACK=40 --array=1-40 code/sim/sim.slurm; fi
