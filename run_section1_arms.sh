#!/usr/bin/env bash
# The whole Section 1 comparison, in the order the machine can run it.
#
# The runs MUST be serialised on this machine. Running the local (MPS) arm
# and the SubQ (API) arm at the same time starves the local model's decode:
# with both running, the machine fell to ~16 MB free pages and arm B's
# per-item latency became bimodal -- 42-105 s on most items, 975-1216 s on
# others, with *identical* generated-token counts. The scores were not
# affected (latency is not a scored metric), but the reported mean latencies
# were inflated. See `docs/SECTION1_ADAPTER_NOTES.md` §13.6.12.
#
# Each benchmark invocation is resumable and skips (item, sample) pairs
# already present in its output file, so the output is cleared before each
# fresh run. A "successful" invocation with an unchanged summary may have
# executed zero items -- always grep the log for "Resuming:".
#
# An arm's PREVIOUS artifact is archived, never deleted. Arm B's original
# run was the one that exposed the missing-schema defect, and arm E's
# original was deleted by accident before its re-run; both were only
# recoverable because the runs are deterministic. An archived run is also
# the only way to compare two harnesses on the same arm later.
#
# Usage:  ./run_section1_arms.sh [arm]      # one of: b, e, d1, all, report, regen
set -euo pipefail

cd "$(dirname "$0")"

MODEL_LOCAL="Qwen/Qwen2.5-Coder-1.5B-Instruct"
ADAPTER="artifacts/sft_full_pure/final_adapter"
MODEL_API="subq-savant-1.4"

# Archive the arm's current artifacts under a timestamped name, so a
# re-run never destroys the measurement it is replacing.
archive() {
  local stem="$1"
  local stamp
  stamp="$(date +%Y%m%d_%H%M%S)"
  local moved=0
  for ext in jsonl summary.json log; do
    local src="artifacts/${stem}.${ext}"
    [ -f "$src" ] || continue
    mv "$src" "artifacts/${stem}.${stamp}.${ext}"
    moved=1
  done
  if [ "$moved" = "1" ]; then
    echo "archived the previous ${stem} run to artifacts/${stem}.${stamp}.*"
  fi
}

run_b() {
  echo "=== arm B: 1.5B base + harness ==="
  archive bench_agent_base
  .venv/bin/python scripts/benchmark_rsrc.py \
    --backend local --model "$MODEL_LOCAL" \
    --split test --prompt-format cue --agent-loop --max-steps 6 \
    --out artifacts/bench_agent_base.jsonl \
    2>&1 | tee artifacts/bench_agent_base.log
}

run_e() {
  echo "=== arm E: 1.5B + SFT + harness ==="
  archive bench_agent_sft
  .venv/bin/python scripts/benchmark_rsrc.py \
    --backend local --model "$MODEL_LOCAL" --adapter "$ADAPTER" \
    --split test --prompt-format chat --agent-loop --max-steps 6 \
    --out artifacts/bench_agent_sft.jsonl \
    2>&1 | tee artifacts/bench_agent_sft.log
}

run_d1() {
  echo "=== arm D + System One: large untrained model, policy governs actions ==="
  set -a; source .env; set +a
  archive bench_subq_agent_sys1_test
  .venv/bin/python scripts/benchmark_rsrc.py \
    --backend subq --model "$MODEL_API" \
    --split test --prompt-format cue --agent-loop --max-steps 6 \
    --temperature 0 --max-new-tokens 4096 --reasoning-effort low \
    --system-one artifacts/system_one --system-one-guide --system-one-enforce \
    --out artifacts/bench_subq_agent_sys1_test.jsonl \
    2>&1 | tee artifacts/bench_subq_agent_sys1_test.log
}

report() {
  echo
  echo "=== the arm table ==="
  .venv/bin/python scripts/final_arm_table.py --json-out artifacts/final_arm_table.json
  echo
  echo "=== the decision rule ==="
  .venv/bin/python scripts/apply_decision_rule.py --json-out artifacts/decision_rule.json
  echo
  echo "=== the §13.6.13 tables ==="
  .venv/bin/python scripts/section1_tables.py --json-out artifacts/section1_tables.json
  echo
  echo "=== the trajectory profiles ==="
  .venv/bin/python scripts/headline_findings.py --json-out artifacts/headline_findings.json
  echo
  echo "=== the cited-claim check ==="
  .venv/bin/python scripts/verify_section1_claims.py
}

# Regenerate every derived artifact from the recorded runs. No benchmark
# is executed, so this is safe to run while nothing else is running.
regen() {
  report
}

case "${1:-all}" in
  b)  run_b ;;
  e)  run_e ;;
  d1) run_d1 ;;
  all)
    run_b
    run_e
    run_d1
    ;;
  report) report ;;
  regen) regen ;;
  *)
    echo "usage: $0 [b|e|d1|all|report|regen]" >&2
    exit 2
    ;;
esac
