#!/bin/bash
#SBATCH --account=compute2-nlin
#SBATCH --partition=condo-artsci
#SBATCH --exclude=c2-node-096,c2-node-102
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:50:00
#SBATCH --job-name=envsimcurve
#SBATCH --output=logs/simcurve_%A_%a.out
# Array task k (1-800): scenario (k-1) / 200, replicate (k-1) % 200 + 1 of the synchronization-curve simulation
# (code/sim/sim_curve.py, B = 200). Measured on the Mac: about 1.6 s per bootstrap draw, so about 5.5 min per
# replicate; the first RIS test (before slicing once per draw) ran over 18 min, so the limit is 50 min.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cd "$SLURM_SUBMIT_DIR"
K=$SLURM_ARRAY_TASK_ID
SC=$(echo a_regional b_local c_hetero d_mixed | cut -d' ' -f$(( (K - 1) / 200 + 1 )))
REP=$(( (K - 1) % 200 + 1 ))
python3 -c "import runpy,sys; sys.argv=['sim_curve.py','rep','$SC','$REP','200']; runpy.run_path('code/sim/sim_curve.py', run_name='__main__')" \
  || echo "simcurve $SC rep $REP failed" >> logs/pack_failed.txt
