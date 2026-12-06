# BIRD GRPO trace on Perlmutter

Slurm job `62732984` completed on two A100 80 GB GPUs. Qwen2.5-Coder-7B-Instruct
trained for three epochs on five BIRD dev questions from `california_schools`.
Four rollouts per question per epoch produced 60 trajectories in 15 training
steps. Five groups had mixed rewards and nonzero actor gradients.

- [Trace events](events/events-training.jsonl) contain assistant turns, SQL
  calls, tool results, errors, and token data. There were 226 tool calls,
  including 172 successful executions and 96 distinct SQL strings.
- [Scored rollouts](rollouts/) contain four records per training step.
- [Run summary](summary.json) and [training log](job.log) record the scores
  and training metrics.
- [Slurm and checkpoint record](slurm-and-checkpoint.txt) verifies the
  completed job and both step-15 actor shards on Perlmutter.
- [Sources](sources.json) and [manifest](manifest.json) identify the model,
  benchmark snapshot, and captured source hashes.

Use `trajectory_id` to join events for one rollout. The published training
log uses placeholders for allocation paths, node identifiers and IP
addresses. The trace contains five questions from the
[BIRD team's June 27, 2024 development split](https://bird-bench.github.io/),
distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
The replay adds model-generated SQL and training metadata.
