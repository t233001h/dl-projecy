#!/usr/bin/env bash
#SBATCH --job-name=faq-bge
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=01:00:00

set -eu
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export PYTHONUTF8=1
python -m faq_system.train "$@"
