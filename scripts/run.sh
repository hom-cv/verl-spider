#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
REPO_ROOT="$PWD"
MODE="${1:-trace}"
[[ "$MODE" == trace || "$MODE" == grpo || "$MODE" == bird-grpo ]] || {
  echo 'Usage: bash scripts/run.sh [trace|grpo|bird-grpo]' >&2; exit 1;
}
source scripts/conda_env.sh
GPU_COUNT=1
if [[ "$MODE" == bird-grpo ]]; then
  GPU_COUNT="${BIRD_GRPO_GPUS:-1}"
  [[ "$GPU_COUNT" == 1 || "$GPU_COUNT" == 2 ]] || {
    echo 'BIRD_GRPO_GPUS must be 1 or 2.' >&2; exit 1;
  }
fi
if [[ "$GPU_COUNT" == 1 ]]; then
  source scripts/select_gpu.sh
fi
RUN_LABEL="${SLURM_JOB_ID:-direct}-${MODE}"
for required in data/sources.json data/mini.parquet models/qwen/config.json; do
  [[ -f "$required" ]] || { echo "Missing $required. Run bash scripts/prepare.sh first." >&2; exit 1; }
done
python - "$MODE" "$GPU_COUNT" <<'PY'
import json
import sys
from pathlib import Path
import torch
from spider_trace.provenance import verify_database
assert torch.cuda.is_available(), 'No CUDA GPU visible. Run on your allocated GPU node, not the login node.'
expected_gpus = int(sys.argv[2])
assert torch.cuda.device_count() == expected_gpus, (
    f'Expected {expected_gpus} visible GPU(s) from the allocation, '
    f'found {torch.cuda.device_count()}. Check the Slurm GPU binding.'
)
sources = json.loads(Path('data/sources.json').read_text())
verify_database(sources)
gpus = [torch.cuda.get_device_properties(i) for i in range(expected_gpus)]
for gpu in gpus:
    print(f'GPU preflight: {gpu.name}, {gpu.total_memory / 2**30:.1f} GiB')
if sys.argv[1] == 'bird-grpo':
    import pyarrow.parquet as pq

    if sources.get('dataset_id') != 'bird-dev' or sources.get('samples') != 5:
        sys.exit('bird-grpo requires exactly five prepared BIRD questions.')
    if pq.ParquetFile('data/mini.parquet').metadata.num_rows != 5:
        sys.exit('The prepared parquet must contain exactly five rows.')
    if any(gpu.total_memory < 70 * 2**30 for gpu in gpus):
        sys.exit('Use an 80 GB Perlmutter GPU for the multi-step BIRD run.')
PY
export RUN_DIR="$REPO_ROOT/runs/${RUN_LABEL}-$(date +%Y%m%d-%H%M%S)"
export TRACE_DIR="$RUN_DIR/events"
export SPIDER_DB_ROOT
SPIDER_DB_ROOT=$(python -c 'import json; print(json.load(open("data/sources.json"))["database_root"])')
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_V1=1
export OMP_NUM_THREADS=1
RAY_CPUS=$(python - "$GPU_COUNT" <<'PY'
import os
import sys

# Reserve CPU slots for the trainer, GPU workers, vLLM servers and agent loop.
requested = 8 if int(sys.argv[1]) == 2 else 4
print(min(requested, len(os.sched_getaffinity(0))))
PY
)
mkdir -p "$TRACE_DIR"
read -r MAX_ASSISTANT_TURNS TOOL_RESPONSE_CHARS PROMPT_TOKENS RESPONSE_TOKENS CONTEXT_TOKENS < <(python -m spider_trace.limits)
python -m spider_trace.provenance "$RUN_DIR"
cp data/sources.json "$RUN_DIR/sources.json"
python -m pip freeze > "$RUN_DIR/environment.freeze.txt"
conda env export > "$RUN_DIR/environment.conda.yaml"
nvidia-smi > "$RUN_DIR/gpus.txt"
VAL_ONLY=True
VAL_BEFORE_TRAIN=True
ROLLOUTS=2
EPOCHS=1
STEPS=1
SAVE_FREQ=-1
RAY_OVERRIDES=()
OPTIMIZER_OFFLOAD=True
OPTIMIZER_OVERRIDES=()
if [[ "$MODE" != trace ]]; then
  VAL_ONLY=False
fi
if [[ "$MODE" == bird-grpo ]]; then
  VAL_BEFORE_TRAIN=False
  ROLLOUTS=4
  EPOCHS=3
  STEPS=15
  SAVE_FREQ=15
  RAY_OVERRIDES+=(+ray_kwargs.ray_init.object_store_memory=1073741824)
  if [[ "$GPU_COUNT" == 2 ]]; then
    # Keep sharded Adam states on GPU to stay within the shared job's RAM limit.
    # The per-tensor update avoids foreach's additional optimizer-sized buffers.
    OPTIMIZER_OFFLOAD=False
    OPTIMIZER_OVERRIDES+=("actor_rollout_ref.actor.optim.override_optimizer_config={foreach:false}")
  fi
fi
# Hybrid vLLM starts with dummy weights. Keep the manager's wake-up path enabled:
# it synchronizes actual actor weights before generation, even in trace mode.
# Validation uses one whole-dataset batch (null), avoiding between-batch sleep/wake
# cycles. vLLM still limits concurrent sequences to max_num_seqs=2 below.
python -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  data.train_files="$REPO_ROOT/data/mini.parquet" \
  data.val_files="$REPO_ROOT/data/mini.parquet" \
  data.train_batch_size=1 data.val_batch_size=null \
  data.max_prompt_length="$PROMPT_TOKENS" data.max_response_length="$RESPONSE_TOKENS" \
  data.val_max_samples="${SPIDER_VAL_SAMPLES:--1}" \
  data.return_raw_chat=True data.filter_overlong_prompts=False data.truncation=error \
  actor_rollout_ref.model.path="$REPO_ROOT/models/qwen" \
  actor_rollout_ref.model.use_remove_padding=False \
  +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.ppo_mini_batch_size=1 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  "actor_rollout_ref.actor.checkpoint.save_contents=[model,extra]" \
  actor_rollout_ref.actor.use_kl_loss=False \
  actor_rollout_ref.actor.fsdp_config.param_offload=True \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload="$OPTIMIZER_OFFLOAD" \
  "${OPTIMIZER_OVERRIDES[@]}" \
  actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.mode=async \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
  actor_rollout_ref.rollout.enforce_eager=True \
  actor_rollout_ref.rollout.free_cache_engine=True \
  actor_rollout_ref.rollout.max_model_len="$CONTEXT_TOKENS" \
  actor_rollout_ref.rollout.max_num_batched_tokens=4096 \
  actor_rollout_ref.rollout.max_num_seqs=2 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.n="$ROLLOUTS" actor_rollout_ref.rollout.temperature=0.7 \
  actor_rollout_ref.rollout.val_kwargs.n=2 \
  actor_rollout_ref.rollout.val_kwargs.do_sample=True \
  actor_rollout_ref.rollout.val_kwargs.temperature=0.7 \
  actor_rollout_ref.rollout.agent.num_workers=1 \
  actor_rollout_ref.rollout.agent.agent_loop_config_path="$REPO_ROOT/config/agents.yaml" \
  actor_rollout_ref.rollout.multi_turn.enable=True \
  actor_rollout_ref.rollout.multi_turn.format=sql \
  actor_rollout_ref.rollout.multi_turn.max_assistant_turns="$MAX_ASSISTANT_TURNS" \
  actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1 \
  actor_rollout_ref.rollout.multi_turn.max_tool_response_length="$TOOL_RESPONSE_CHARS" \
  actor_rollout_ref.rollout.multi_turn.tool_config_path="$REPO_ROOT/config/tools.yaml" \
  custom_reward_function.path="$REPO_ROOT/spider_trace/reward.py" \
  custom_reward_function.name=compute_score \
  trainer.logger='[console]' trainer.project_name=verl-spider \
  trainer.experiment_name="$RUN_LABEL" \
  trainer.nnodes=1 trainer.n_gpus_per_node="$GPU_COUNT" \
  trainer.val_only="$VAL_ONLY" trainer.val_before_train="$VAL_BEFORE_TRAIN" \
  trainer.total_epochs="$EPOCHS" trainer.total_training_steps="$STEPS" \
  trainer.save_freq="$SAVE_FREQ" trainer.test_freq=-1 trainer.resume_mode=disable \
  trainer.default_local_dir="$RUN_DIR/checkpoints" \
  trainer.validation_data_dir="$RUN_DIR/validation" \
  trainer.rollout_data_dir="$RUN_DIR/rollouts" \
  ray_kwargs.ray_init.num_cpus="$RAY_CPUS" \
  "${RAY_OVERRIDES[@]}" \
  2>&1 | tee "$RUN_DIR/job.log"
python scripts/inspect_trace.py "$TRACE_DIR"
if [[ "$MODE" == bird-grpo ]]; then
  python - "$TRACE_DIR" "$RUN_DIR/checkpoints" "$RUN_DIR/rollouts" <<'PY'
import json
import sys
from collections import Counter
from pathlib import Path

trace, checkpoints, rollouts = map(Path, sys.argv[1:])
starts, completes = Counter(), Counter()
for path in trace.glob("events-*.jsonl"):
    with path.open() as stream:
        for line in stream:
            record = json.loads(line)
            if record["event"] == "start":
                starts[record["trajectory_id"]] = record["sample_index"]
            if record["event"] == "complete":
                completes[record["trajectory_id"]] += 1
questions = Counter(starts.values())
if sorted(questions.values()) != [12] * 5 or dict.fromkeys(starts, 1) != completes:
    sys.exit(f"Expected 12 complete training trajectories per question. Found {dict(questions)}.")
if not list((checkpoints / "global_step_15" / "actor").glob("model_world_size_*_rank_*.pt")):
    sys.exit("Final step-15 actor checkpoint is missing.")
mixed_rewards = 0
for step in range(1, 16):
    path = rollouts / f"{step}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != 4 or any(row["step"] != step for row in rows):
        sys.exit(f"Expected four scored rollouts at training step {step}.")
    mixed_rewards += len({row["score"] for row in rows}) > 1
print("Verified 60 training trajectories across five questions and the final actor checkpoint.")
print(f"Groups with mixed rewards: {mixed_rewards}/15.")
PY
fi
