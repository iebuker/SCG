#!/bin/bash
#SBATCH --job-name=scg_modules
#SBATCH --partition=pascalnodes
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=%x_%j.log
# One simulated dataset: fit, SCG calls, then the comparison with the truth.
#     cd pipeline && sbatch run_modules.sh N SEED
set -eo pipefail
umask 0077
N=${1:?usage: sbatch run_modules.sh N SEED}
SEED=${2:?usage: sbatch run_modules.sh N SEED}
REPO=$(dirname "$SLURM_SUBMIT_DIR")
OUT=runs/n${N}_seed${SEED}

module load Anaconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "/data/user/$USER/envs/scg"
unset PYTHONHOME
# the repository itself, not the copy of scr installed in the environment
export PYTHONPATH=$REPO PYTHONNOUSERSITE=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

(cd "$REPO" && git log -1 --format='SCG %h %s')
python -c "import scr, torch; print(scr.__file__, torch.__version__); assert torch.cuda.is_available(), 'no GPU'"
python -u fit_modules.py "$N" "$SEED" "$OUT"
python -u assess_fit.py "$OUT"
