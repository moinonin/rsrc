#!/usr/bin/env bash
# benchmark_subq_agent.sh
#
# Arm D of the research plan (docs/SECTION1_ADAPTER_NOTES.md §13.3): the LARGE
# untrained model (SubQ API) driving the FULL multi-step harness — real
# Rosolver tool execution, structured state feedback, deterministic grading
# against the isolated ground truth.
#
# This is the load-bearing run for the central hypothesis: a small trained
# model + harness (arm E) versus a large untrained model + harness (arm D).
# Arms B (0/52) and E (32/52, 8/12 experiments = the reference ceiling) are
# already complete.
#
# What this measures: multi-step verified problem solving. Each item runs up
# to MAX_STEPS tool calls; the trajectory is graded accepted/rejected/
# inconclusive by src/rsrc/evaluation/evaluator.py. verified_success =
# decision == accepted.
#
# Usage:
#   SUBQ_API_KEY=... ./benchmark_subq_agent.sh
#   SUBQ_API_KEY=... MAX_ITEMS=2 ./benchmark_subq_agent.sh     # smoke test
#
# Environment:
#   SUBQ_API_KEY      required
#   SUBQ_MODEL        default subq-savant-1.4
#   SPLIT             train|validation|test   (default test)
#   PROMPT_FORMAT     plain|cue|chat          (default cue)
#   MAX_STEPS         tool calls per item     (default 6)
#   MAX_ITEMS         limit items             (default: all)
#   TEMPERATURE       decoding temperature    (default 0)
#   MAX_NEW_TOKENS    per-step budget         (default 4096; reasoning tokens
#                     count against this — see §13.6.4)
#   REASONING_EFFORT  SubQ reasoning effort   (default low)
#   OUT               JSONL output path
#
# Notes:
# - Results are resumable; the resume key includes backend/model/prompt-format/
#   max-steps/temperature/max-new-tokens, so an interrupted run continues.
# - Each tool call costs one API generation, so a full 52-item run at
#   MAX_STEPS=6 is up to ~312 calls. Start with MAX_ITEMS=2 to smoke test.
# - Raw per-step generations and the evaluator payload are stored per item, so
#   failures can be diagnosed offline without re-paying for API calls.

set -euo pipefail

: "${SUBQ_API_KEY:?Error: set SUBQ_API_KEY}"

MODEL="${SUBQ_MODEL:-subq-savant-1.4}"
SPLIT="${SPLIT:-test}"
PROMPT_FORMAT="${PROMPT_FORMAT:-cue}"
MAX_STEPS="${MAX_STEPS:-6}"
MAX_ITEMS="${MAX_ITEMS:-}"
TEMPERATURE="${TEMPERATURE:-0}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-4096}"
REASONING_EFFORT="${REASONING_EFFORT:-low}"
OUT="${OUT:-artifacts/bench_subq_agent_${SPLIT}.jsonl}"

ARGS=(
  --backend subq
  --model "$MODEL"
  --split "$SPLIT"
  --prompt-format "$PROMPT_FORMAT"
  --agent-loop
  --max-steps "$MAX_STEPS"
  --temperature "$TEMPERATURE"
  --max-new-tokens "$MAX_NEW_TOKENS"
  --reasoning-effort "$REASONING_EFFORT"
  --out "$OUT"
)

if [[ -n "$MAX_ITEMS" ]]; then
  ARGS+=(--max-items "$MAX_ITEMS")
fi

.venv/bin/python scripts/benchmark_rsrc.py "${ARGS[@]}" "$@" 2>&1 | tee "${OUT%.jsonl}.log"
