#!/usr/bin/env bash
# rerun_arrhenius_arm_e.sh
#
# Re-run the Arrhenius section of arm E (1.5B + SFT adapter + full harness)
# against the *centred* Arrhenius curriculum, and verify the result against
# the original run.
#
# Why this exists
# ---------------
# The corpus asks for `k = A*exp(-Ea/(R*T))` with three free parameters. In
# log space that law has rank exactly 2 (`ln k = ln A - (Ea/R)/T`), so `Ea`
# and `R` are never jointly identifiable from `k(T)` data. The evaluator
# correctly returns `inconclusive`, which is why 4 of the 12 test experiments
# cannot be accepted by any planner — including arm E.
#
# The fix (docs/REFS.md, verified in docs/SECTION1_ADAPTER_NOTES.md
# §13.6.3.5.1) is to recentre the parameterisation on a reference temperature:
#
#     k(T) = k_ref * exp[-B * (1/T - 1/T_ref)],    B = Ea/R
#
# That drops the parameter correlation from 0.9855 to 0.4979 and the
# condition number from 11.7 to 1.73; the real rosolver_calibrate tool then
# reports `statistically_supported` and all 4 Arrhenius experiments grade
# `accepted` with parameter recovery 0.1-0.5%.
#
# Steps
# -----
# 1. Patch the Arrhenius calibration target in the curated split (the
#    assistant target AND the prompt's `variables` block, so prompt and
#    label stay consistent).
# 2. Re-run only the Arrhenius items of arm E against the patched split.
# 3. Compare against the original arm E run.
#
# IMPORTANT: the SFT adapter was trained on the 3-parameter form and will
# reproduce it unless the corpus changed. Step 1 changes the corpus; if the
# adapter still emits `free_params: ["A","Ea","R"]`, the adapter needs
# retraining on the patched split (or the run will show the old behaviour).
# The comparison in step 3 reports the emitted free_params so this is visible.
#
# Usage:
#   ./rerun_arrhenius_arm_e.sh                 # full re-run of the section
#   DRY_RUN=1 ./rerun_arrhenius_arm_e.sh       # patch only, no model calls
#   MAX_STEPS=6 ./rerun_arrhenius_arm_e.sh     # override the step cap
#
# Environment:
#   SPLIT        curated split to use      (default data/curated/sft.test.jsonl)
#   SEED_FILTER  seed-family substring     (default arrhenius)
#   ADAPTER      SFT adapter dir           (default artifacts/sft_full_pure/final_adapter)
#   MODEL        base model                (default Qwen/Qwen2.5-Coder-1.5B-Instruct)
#   PROMPT       prompt format             (default chat — same as arm E)
#   MAX_STEPS    tool calls per item       (default 6 — same as arm E)
#   MAX_NEW_TOKENS generation budget       (default 512 — same as arm E)
#   DATA_ROOT    dataset root              (default data)
#   OUT          output JSONL              (default artifacts/bench_agent_sft_arrhenius_centred.jsonl)
#   DRY_RUN      1 = patch and report, do not call the model
#   RESUME       1 = keep an existing output file and resume it (the
#                 benchmark skips (item, sample) pairs already present);
#                 default 0 clears the output first so a re-run is a fresh
#                 experiment

set -euo pipefail

SPLIT="${SPLIT:-data/curated/sft.test.jsonl}"
SEED_FILTER="${SEED_FILTER:-arrhenius}"
ADAPTER="${ADAPTER:-artifacts/sft_full_pure/final_adapter}"
MODEL="${MODEL:-Qwen/Qwen2.5-Coder-1.5B-Instruct}"
PROMPT="${PROMPT:-chat}"
MAX_STEPS="${MAX_STEPS:-6}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-512}"
DATA_ROOT="${DATA_ROOT:-data}"
OUT="${OUT:-artifacts/bench_agent_sft_${SEED_FILTER}_centred.jsonl}"
DRY_RUN="${DRY_RUN:-0}"

PATCHED="${SPLIT%.jsonl}.arrhenius_centred.jsonl"

echo "== Step 1: patch the Arrhenius calibration target =="
.venv/bin/python scripts/patch_arrhenius_calibration.py \
  --split "$SPLIT" \
  --data-root "$DATA_ROOT" \
  ${DRY_RUN:+--dry-run}

if [[ "$DRY_RUN" != "1" ]]; then
  echo
  echo "== Step 2: re-run arm E on the Arrhenius items only =="
  # The benchmark harness is resumable: it skips (item, sample) pairs already
  # present in the output file. A re-run of this script is a fresh experiment,
  # so the previous output is cleared unless RESUME=1 is set explicitly.
  if [[ "${RESUME:-0}" != "1" ]]; then
    rm -f "$OUT" "${OUT%.jsonl}.summary.json"
  fi
  .venv/bin/python scripts/benchmark_rsrc.py \
    --backend local \
    --model "$MODEL" \
    --adapter "$ADAPTER" \
    --data "$PATCHED" \
    --split test \
    --seed-filter "$SEED_FILTER" \
    --prompt-format "$PROMPT" \
    --agent-loop \
    --max-steps "$MAX_STEPS" \
    --max-new-tokens "$MAX_NEW_TOKENS" \
    --data-root "$DATA_ROOT" \
    --out "$OUT" 2>&1 | tee "${OUT%.jsonl}.log"

  echo
  echo "== Step 3: compare against the original arm E run =="
  .venv/bin/python scripts/compare_arrhenius_runs.py \
    --original artifacts/bench_agent_sft.jsonl \
    --centred "$OUT"
fi
