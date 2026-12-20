#!/bin/bash
#SBATCH --account=compute2-nlin
#SBATCH --partition=condo-artsci
#SBATCH --exclude=c2-node-096,c2-node-102
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:45:00
#SBATCH --job-name=envtruth
#SBATCH --output=logs/truth_%A_%a.out
# Pack job k runs lines k, k+NPACK, ... of $TASKS; each line holds the arguments of truth_level.py.
# Failures go to logs/pack_failed.txt and the job moves on. Each task skips itself if its output exists.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cd "$SLURM_SUBMIT_DIR"
N=$(wc -l < "$TASKS")
for (( line=SLURM_ARRAY_TASK_ID; line<=N; line+=NPACK )); do
  ARGS=$(sed -n "${line}p" "$TASKS")
  python3 -c "import runpy,sys; sys.argv=['truth_level.py']+'$ARGS'.split(); runpy.run_path('code/sim/truth_level.py', run_name='__main__')" \
    || echo "truth $ARGS job $SLURM_JOB_ID" >> logs/pack_failed.txt
done
