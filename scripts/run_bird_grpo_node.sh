#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
archive="${1:?Pass the absolute path to the packed verl-spider environment}"
[[ -s "$archive" ]] || { echo "Missing environment archive: $archive" >&2; exit 1; }
local_dir=$(mktemp -d /tmp/bird-grpo.XXXXXX)
trap 'rm -rf "$local_dir"' EXIT
mkdir -p "$local_dir/env" "$local_dir/hf-datasets" "$local_dir/ray"
tar -xzf "$archive" -C "$local_dir/env"
"$local_dir/env/bin/python" "$local_dir/env/bin/conda-unpack"
"$local_dir/env/bin/python" scripts/patch_bird_rollout.py
export SPIDER_CONDA_ENV="$local_dir/env"
export HF_DATASETS_CACHE="$local_dir/hf-datasets" RAY_TMPDIR="$local_dir/ray"
export PYTHONUNBUFFERED=1 BIRD_GRPO_GPUS=2
bash scripts/run.sh bird-grpo
