#!/bin/bash
#SBATCH --account=compute2-nlin
#SBATCH --partition=condo-artsci
#SBATCH --exclude=c2-node-096,c2-node-102
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:40:00
#SBATCH --job-name=envlev
#SBATCH --output=logs/lev_%A_%a.out
# One chunk of the California level bootstrap (code/boot_levels.py): 5 of the 300 draws.
# Measured on the Mac: 13 s per draw; expect about 35 s per draw on RIS, so about 3-4 min per chunk.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cd "$SLURM_SUBMIT_DIR"
python3 -c "import runpy,sys; sys.argv=['boot_levels.py','$SLURM_ARRAY_TASK_ID','60','300']; runpy.run_path('code/boot_levels.py', run_name='__main__')"
