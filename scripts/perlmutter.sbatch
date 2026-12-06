#!/usr/bin/env bash
#SBATCH --job-name=spider-trace
#SBATCH --constraint=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --qos=shared
#SBATCH --time=00:45:00
#SBATCH --output=slurm-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
if [[ "${MODE:-trace}" == bird-grpo ]]; then
    srun --ntasks=1 --cpu-bind=none bash -l scripts/run_bird_grpo_node.sh \
        "${BIRD_GRPO_ENV_ARCHIVE:?Provide a packed verl-spider Conda environment}"
else
    srun --ntasks=1 --cpu-bind=none bash scripts/run.sh "${MODE:-trace}"
fi
