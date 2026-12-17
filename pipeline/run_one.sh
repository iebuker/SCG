#!/bin/bash
#SBATCH --job-name=scg_study
#SBATCH --partition=pascalnodes
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.log
# One dataset through the four steps. A step whose file exists is skipped, so a job
# that ran out of time can be submitted again. From pipeline/:
#     sbatch run_one.sh N SEED                  one dataset
#     sbatch --array=1-20 run_one.sh N          seeds 1 to 20, one job each
set -eo pipefail
umask 0077
N=${1:?usage: sbatch run_one.sh N SEED}
SEED=${2:-${SLURM_ARRAY_TASK_ID:?give a seed or an --array}}
REPO=$(dirname "$SLURM_SUBMIT_DIR")
OUT=runs/n${N}_seed${SEED}

module load Anaconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "/data/user/$USER/envs/scg"
unset PYTHONHOME
# the repository itself, not the copy of scr installed in the environment
export PYTHONPATH=$REPO PYTHONNOUSERSITE=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

(cd "$REPO" && git log -1 --format='SCG %h %s')
python -c "import h5py, torch; assert torch.cuda.is_available(), 'no GPU'"
[ -f "$OUT/data.h5" ] || python -u simulate.py "$N" "$SEED" "$OUT"
[ -f "$OUT/fit.h5" ] || python -u fit.py "$OUT"
[ -f "$OUT/calls.h5" ] || python -u identify.py "$OUT"
python -u assess.py "$OUT"
