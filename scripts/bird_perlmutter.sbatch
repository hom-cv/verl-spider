#!/usr/bin/env bash
#SBATCH --job-name=bird-trace
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --qos=shared
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
srun --ntasks=1 python3 -m spider_trace.bird_trace "$@"
