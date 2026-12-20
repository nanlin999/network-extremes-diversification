#!/bin/bash
#SBATCH --account=compute2-nlin
#SBATCH --partition=condo-artsci
#SBATCH --exclude=c2-node-096,c2-node-102
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:40:00
#SBATCH --job-name=envsim
#SBATCH --output=logs/sim_%A_%a.out
# Pack job k runs lines k, k+NPACK, k+2*NPACK, ... of code/sim/tasks.txt ("scenario rep"); failures are
# logged to logs/pack_failed.txt and the job moves on. Each task skips itself if its output exists.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cd "$SLURM_SUBMIT_DIR"
NPACK=${NPACK:-40}
N=$(wc -l < code/sim/tasks.txt)
for (( line=SLURM_ARRAY_TASK_ID; line<=N; line+=NPACK )); do
  read SCEN REP < <(sed -n "${line}p" code/sim/tasks.txt)
  python3 -c "import runpy,sys; sys.argv=['sim_task.py','$SCEN','$REP']; runpy.run_path('code/sim/sim_task.py', run_name='__main__')" \
    || echo "$SCEN $REP job $SLURM_JOB_ID" >> logs/pack_failed.txt
done
