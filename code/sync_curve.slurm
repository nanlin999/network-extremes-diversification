#!/bin/bash
#SBATCH --account=compute2-nlin
#SBATCH --partition=condo-artsci
#SBATCH --exclude=c2-node-096,c2-node-102
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:20:00
#SBATCH --job-name=envcurve
#SBATCH --output=logs/curve_%A_%a.out
# One distance of the synchronization curve with refitted-level bootstrap intervals (code/distance_routines.py).
# Measured on the Mac: about 35 s per distance (300 refit draws); expect 1-3 min on RIS. Public data only.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cd "$SLURM_SUBMIT_DIR"
python3 -c "import runpy,sys; sys.argv=['distance_routines.py','--K','1','--B','100','--refit','--dists','5,10,15,20,30,40,60,80,100,150,200','--task','$SLURM_ARRAY_TASK_ID']; runpy.run_path('code/distance_routines.py', run_name='__main__')"
