#!/bin/bash
#SBATCH --account=compute2-nlin
#SBATCH --partition=condo-artsci
#SBATCH --exclude=c2-node-096,c2-node-102
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:45:00
#SBATCH --job-name=envboot
#SBATCH --output=logs/boot_%A_%a.out
# Pack job k runs lines k, k+NPACK, k+2*NPACK, ... of code/sim/boot_tasks.txt ("scenario rep"); failures are
# logged to logs/boot_failed.txt and the job moves on. Each task skips itself if its output exists.
# Measured on RIS (test job 5111334): about 13 min per replicate with B = 200, so 4 tasks per pack job.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cd "$SLURM_SUBMIT_DIR"
NPACK=${NPACK:-200}
N=$(wc -l < code/sim/boot_tasks.txt)
for (( line=SLURM_ARRAY_TASK_ID; line<=N; line+=NPACK )); do
  read SCEN REP < <(sed -n "${line}p" code/sim/boot_tasks.txt)
  python3 -c "import runpy,sys; sys.argv=['sim_boot.py','$SCEN','$REP','200']; runpy.run_path('code/sim/sim_boot.py', run_name='__main__')" \
    || echo "$SCEN $REP job $SLURM_JOB_ID" >> logs/boot_failed.txt
done
