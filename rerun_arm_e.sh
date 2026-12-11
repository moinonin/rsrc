#!/usr/bin/env bash
# Re-run arm E (1.5B + SFT LoRA) on the repaired harness.
#
# Why this exists: arm E's recorded 32/52 was measured on the *pre-repair*
# harness, before the tool schemas, the reply format and the argument-shape
# notes were in the prompt. Every other arm in the comparison table has been
# re-run on the repaired harness, so arm E has to be too, or the comparison
# is not like-for-like.
#
# The benchmark is resumable and skips (item, sample) pairs already in the
# output file, so the output MUST be cleared before a fresh run. Leaving it
# in place produces a "successful" invocation that executes zero items --
# always check the log for a "Resuming:" line.
#
# Usage:  ./rerun_arm_e.sh
set -euo pipefail

cd "$(dirname "$0")"

OUT="artifacts/bench_agent_sft.jsonl"

rm -f "$OUT" "${OUT%.jsonl}.summary.json" artifacts/bench_agent_sft.log

.venv/bin/python scripts/benchmark_rsrc.py \
  --backend local \
  --model Qwen/Qwen2.5-Coder-1.5B-Instruct \
  --adapter artifacts/sft_full_pure/final_adapter \
  --split test \
  --prompt-format chat \
  --agent-loop \
  --max-steps 6 \
  --out "$OUT" \
  2>&1 | tee artifacts/bench_agent_sft.log
