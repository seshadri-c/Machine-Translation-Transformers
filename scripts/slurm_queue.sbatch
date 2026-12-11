#!/usr/bin/env bash
#SBATCH -A cvit
#SBATCH -p u22
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 08:00:00
#SBATCH -x gnode066,gnode011,gnode035,gnode012,gnode042
# sbatch --export=ALL,CFG=base,SEEDS="0 1 2 3 4" scripts/slurm_queue.sbatch   (run from the repo root)
cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate
bash scripts/run_queue.sh "${CFG}" "${SEEDS}" runs
