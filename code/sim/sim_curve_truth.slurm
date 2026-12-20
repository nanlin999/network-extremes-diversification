#!/bin/bash
#SBATCH --account=compute2-nlin
#SBATCH --partition=condo-artsci
#SBATCH --exclude=c2-node-096,c2-node-102
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --job-name=envcurvetruth
#SBATCH --output=logs/simcurvetruth_%A_%a.out
# Finite-level truth of the synchronization curve, 1,000 simulated years, one scenario per array task (1-4).
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cd "$SLURM_SUBMIT_DIR"
S=$(echo a_regional b_local c_hetero d_mixed | cut -d' ' -f$SLURM_ARRAY_TASK_ID)
python3 -c "import runpy,sys; sys.argv=['sim_curve.py','truth','$S']; runpy.run_path('code/sim/sim_curve.py', run_name='__main__')"
