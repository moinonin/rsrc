#!/usr/bin/env bash
# benchmark_subq_full.sh
#
# SubQ API arm of the RSRC prompt-only benchmark. Thin wrapper around
# scripts/benchmark_rsrc.py so this backend uses the same prompts, scoring,
# resume logic and metrics as every local model run.
#
# What this measures: single-turn next-action prediction on RSRC SFT items
# (arm A/C, prompt only). It does NOT execute Rosolver tools or grade final
# answers, so it cannot test the small-model+harness hypothesis by itself.
#
# Usage:
#   SUBQ_API_KEY=... ./benchmark_subq_full.sh
#   SUBQ_API_KEY=... LIMIT=10 ./benchmark_subq_full.sh          # smoke test
#   SUBQ_API_KEY=... SPLIT=test PROMPT_FORMAT=chat ./benchmark_subq_full.sh
#
# Environment:
#   SUBQ_API_KEY   required
#   SUBQ_MODEL     default subq-savant-1.4
#   SPLIT          train|validation|test            (default test)
#   PROMPT_FORMAT  plain|cue|chat                   (default cue)
#   LIMIT          max items                        (default: all in split)
#   SAMPLES        samples per item                 (default 1)
#   TEMPERATURE    decoding temperature             (default 0)
#   MAX_NEW_TOKENS generation budget                (default 160)
#   OUT            JSONL output path
#
# Notes:
# - ``cue`` keeps the benchmark identical to earlier SubQ runs. For arm
#   comparisons against local chat-template results, pass PROMPT_FORMAT=chat.
# - Results are resumable: rerunning the same OUT skips completed items.
# - Raw generations are stored, so you can rescore without paying for new API
#   calls.
# - Do not compare these numbers to a local run with a different
#   PROMPT_FORMAT, decoding setting or item set.

set -euo pipefail

: "${SUBQ_API_KEY:?Error: set SUBQ_API_KEY}"

MODEL="${SUBQ_MODEL:-subq-savant-1.4}"
SPLIT="${SPLIT:-test}"
PROMPT_FORMAT="${PROMPT_FORMAT:-cue}"
LIMIT="${LIMIT:-}"
SAMPLES="${SAMPLES:-1}"
TEMPERATURE="${TEMPERATURE:-0}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-4096}"
REASONING_EFFORT="${REASONING_EFFORT:-}"
OUT="${OUT:-artifacts/bench_subq_${SPLIT}.jsonl}"

ARGS=(
  --backend subq
  --model "$MODEL"
  --split "$SPLIT"
  --prompt-format "$PROMPT_FORMAT"
  --samples-per-item "$SAMPLES"
  --temperature "$TEMPERATURE"
  --max-new-tokens "$MAX_NEW_TOKENS"
  --out "$OUT"
)

if [[ -n "$LIMIT" ]]; then
  ARGS+=(--max-items "$LIMIT")
fi

if [[ -n "$REASONING_EFFORT" ]]; then
  ARGS+=(--reasoning-effort "$REASONING_EFFORT")
fi

.venv/bin/python scripts/benchmark_rsrc.py "${ARGS[@]}" "$@"
