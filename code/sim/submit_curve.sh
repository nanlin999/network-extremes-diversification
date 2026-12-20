#!/bin/bash
# Synchronization-curve simulation. Done = 4 files sim_out/curve/truth_<scen>.npz (3,000 years each) and 200 files
# sim_out/curve/<scen>/rep_*.npz for each of the 4 scenarios (800 in all). Tasks skip finished outputs.
# Usage: bash code/sim/submit_curve.sh test  (truth for all scenarios + task 1)  |  ... full  (tasks 1-800)
set -e
cd "${PROJECT_DIR:?set PROJECT_DIR to the project folder on the cluster}"
mkdir -p logs sim_out/curve
if [ "$1" = "test" ]; then
  sbatch --array=1-4 code/sim/sim_curve_truth.slurm
  sbatch --array=1 code/sim/sim_curve.slurm
else
  sbatch --array=1-800%200 code/sim/sim_curve.slurm
fi
