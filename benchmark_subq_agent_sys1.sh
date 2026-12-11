#!/usr/bin/env bash
# benchmark_subq_agent_sys1.sh
#
# Arm D + System One: the LARGE UNTRAINED model with the fast policy
# governing action selection.
#
# This closes the table the research plan needs (docs/SECTION1_ADAPTER_NOTES.md
# §13.3). The System One policy is backend-agnostic -- it operates on the
# execution state, not on the model -- so the same policy artifact
# (artifacts/system_one) that governs the 1.5B SFT arm can govern the
# large untrained arm, which isolates the *model* variable.
#
# What it tests: does the fast policy close the gap that the untrained
# large model cannot close on its own? The large model independently finds
# the right scientific move -- it fixes R as a known constant and derives
# the linearisation ln(k) = ln(A) - Ea/(R*T) -- but cannot express the fix
# in the parameterisation the evaluator grades. A model that finds the fix
# but cannot express it in the graded form is exactly the case a fast
# policy with deterministic repair exists for.
#
# Usage:
#   set -a && source .env && set +a
#   ./benchmark_subq_agent_sys1.sh
#   MAX_ITEMS=2 ./benchmark_subq_agent_sys1.sh    # smoke test
#
# Environment:
#   SUBQ_API_KEY      required
#   SUBQ_MODEL        default subq-savant-1.4
#   SPLIT             default test
#   MAX_STEPS         default 6
#   MAX_ITEMS         limit items (default: all)
#   SYSTEM_ONE        policy artifact (default artifacts/system_one)
#   OUT               JSONL output path

set -euo pipefail

: "${SUBQ_API_KEY:?Error: set SUBQ_API_KEY}"

MODEL="${SUBQ_MODEL:-subq-savant-1.4}"
SPLIT="${SPLIT:-test}"
MAX_STEPS="${MAX_STEPS:-6}"
MAX_ITEMS="${MAX_ITEMS:-}"
TEMPERATURE="${TEMPERATURE:-0}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-4096}"
REASONING_EFFORT="${REASONING_EFFORT:-low}"
SYSTEM_ONE="${SYSTEM_ONE:-artifacts/system_one}"
OUT="${OUT:-artifacts/bench_subq_agent_sys1_${SPLIT}.jsonl}"

ARGS=(
  --backend subq
  --model "$MODEL"
  --split "$SPLIT"
  --prompt-format cue
  --agent-loop
  --max-steps "$MAX_STEPS"
  --temperature "$TEMPERATURE"
  --max-new-tokens "$MAX_NEW_TOKENS"
  --reasoning-effort "$REASONING_EFFORT"
  --system-one "$SYSTEM_ONE"
  --system-one-guide
  --system-one-enforce
  --out "$OUT"
)

if [[ -n "$MAX_ITEMS" ]]; then
  ARGS+=(--max-items "$MAX_ITEMS")
fi

.venv/bin/python scripts/benchmark_rsrc.py "${ARGS[@]}" "$@" 2>&1 | tee "${OUT%.jsonl}.log"
