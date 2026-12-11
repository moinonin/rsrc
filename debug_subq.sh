#!/usr/bin/env bash
# debug_subq.sh

set -euo pipefail

SUBQ_API_KEY="${SUBQ_API_KEY:-}"
if [[ -z "$SUBQ_API_KEY" ]]; then
  echo "Error: Set SUBQ_API_KEY"
  exit 1
fi

PROMPT_FILE="${1:-prompt.txt}"
PROMPT="$(cat "$PROMPT_FILE")"

JSON_PAYLOAD=$(jq -n --arg model "subq-savant-1.4" --arg input "$PROMPT" \
  '{model: $model, input: $input}')

# Full response for debugging
curl -s https://api.subq.ai/v1/responses \
  -H "Authorization: Bearer $SUBQ_API_KEY" \
  -H "Content-Type: application/json" \
  -d "$JSON_PAYLOAD" | jq '.'
