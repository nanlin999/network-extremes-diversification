#!/bin/bash
#SBATCH --account=compute2-nlin
#SBATCH --partition=condo-artsci
#SBATCH --exclude=c2-node-096,c2-node-102
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:30:00
#SBATCH --job-name=lodes7
#SBATCH --output=logs/lodes7_%A_%a.out
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cd "$SLURM_SUBMIT_DIR"
YEAR=$(( 2005 + SLURM_ARRAY_TASK_ID ))
python3 -c "import runpy,sys; sys.argv=['x','$YEAR']; runpy.run_path('code/lodes_task.py')"
