#!/usr/bin/env bash
# test_subq_format.sh

set -euo pipefail

SUBQ_API_KEY="${SUBQ_API_KEY:-}"
if [[ -z "$SUBQ_API_KEY" ]]; then
  echo "Error: Set SUBQ_API_KEY environment variable first"
  exit 1
fi

# Read prompt from file (cleaner than embedding)
PROMPT_FILE="${1:-prompt.txt}"

if [[ ! -f "$PROMPT_FILE" ]]; then
  echo "Usage: $0 <prompt-file>"
  echo "Create prompt.txt with your full prompt first"
  exit 1
fi

PROMPT="$(cat "$PROMPT_FILE")"

# Escape for JSON safely using jq
JSON_PAYLOAD=$(jq -n --arg model "subq-savant-1.4" --arg input "$PROMPT" \
  '{model: $model, input: $input}')

curl -s https://api.subq.ai/v1/responses \
  -H "Authorization: Bearer $SUBQ_API_KEY" \
  -H "Content-Type: application/json" \
  -d "$JSON_PAYLOAD" | jq -r '(.output[] | select(.type == "message") | .content[0].text) // .error.message'
