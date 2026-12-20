#!/bin/bash
# Finite-level truth (code/sim/truth_level.py): levels (4 tasks, 10,000 years each) -> counts (1,000 years per
# chunk) -> merge. Run from anywhere; jobs are chained with --dependency=afterany.
#   test: levels + chunks 1-2 per scenario (2,000 years), then merge.  Check logs/truth_*.out and timing.
#   full: chunks 1-100 per scenario (100,000 years; existing chunks are skipped), then merge.
# Done = sim_out/levels/<scen>.npz (4), sim_out/tcount/<scen>/c_*.npz (100 per scenario, 400 in all),
#        sim_out/truth_level_<scen>.npz (4).
set -e
cd "${PROJECT_DIR:?set PROJECT_DIR to the project folder on the cluster}"
mkdir -p logs sim_out
MODE=$1; NCH=$([ "$MODE" = "test" ] && echo 2 || echo 100)
SC="a_regional b_local c_hetero d_mixed"
for s in $SC; do echo "levels $s"; done > code/sim/truth_levels.txt
for c in $(seq 1 $NCH); do for s in $SC; do echo "count $s $c"; done; done > code/sim/truth_counts.txt
echo merge > code/sim/truth_merge.txt
NC=$(( 4 * NCH )); NP=$(( NC < 40 ? NC : 40 ))
DEP=""
if [ "$MODE" = "test" ] || [ ! -f sim_out/levels/d_mixed.npz ]; then
  J1=$(sbatch --parsable --export=ALL,TASKS=code/sim/truth_levels.txt,NPACK=4 --array=1-4 code/sim/truth.slurm)
  DEP="--dependency=afterok:$J1"; echo "levels job $J1"
fi
J2=$(sbatch --parsable $DEP --export=ALL,TASKS=code/sim/truth_counts.txt,NPACK=$NP --array=1-$NP code/sim/truth.slurm)
J3=$(sbatch --parsable --dependency=afterany:$J2 --export=ALL,TASKS=code/sim/truth_merge.txt,NPACK=1 --array=1 --time=00:10:00 code/sim/truth.slurm)
echo "count job $J2 ($NP packs, $NC chunks), merge job $J3"
