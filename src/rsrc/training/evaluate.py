"""Evaluate the scientific-LLM baseline on RSRC-EVAL.

Usage (Sprint 6 exit gate):

    PYTHONPATH=src .venv/bin/python -m rsrc.training.evaluate \
        --model artifacts/sci-llm --dataset data/releases/rsrc-v0.1.0/eval --limit 20

The zero-shot baseline runs hosted open models through Ollama Cloud and writes
``metrics.json`` plus a model card next to the model directory. It fails with a
clear error when OLLAMA_API_KEY is missing; it never fabricates metrics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rsrc.training.baselines import evaluate_llm_items, evaluate_llm_items_with

SYSTEM = (
    "You are the RSRC scientific-LLM baseline. Answer strictly from the supplied "
    "problem and observations; emit valid Rosolver tool calls; never present an "
    "unverified hypothesis as a confirmed law."
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RSRC scientific-LLM evaluation")
    parser.add_argument("--model", default="artifacts/sci-llm", help="model artifact directory")
    parser.add_argument("--model-name", default=None, help="hosted model id (default: read from card)")
    parser.add_argument("--dataset", required=True, help="directory containing eval.jsonl")
    parser.add_argument("--limit", type=int, default=20, help="maximum eval items per kind")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument(
        "--no-think",
        action="store_true",
        help="append the /no_think soft switch (qwen-family thinking models)",
    )
    parser.add_argument(
        "--provider",
        default="ollama",
        choices=["ollama", "nvidia", "gemini", "ollama_local"],
        help="hosting provider for the baseline model",
    )
    args = parser.parse_args(argv)

    dataset = Path(args.dataset)
    items_path = dataset / "eval.jsonl"
    if not items_path.exists():
        print(json.dumps({"ok": False, "error": f"missing {items_path}"}))
        return 1
    items = [json.loads(line) for line in items_path.read_text().splitlines() if line.strip()]

    # Precedence: explicit flag > provider default. The stored card documents a
    # previous run and never selects the model for a different provider.
    model_name = args.model_name or _default_model(args.provider)
    selected: list[dict] = []
    per_kind: dict[str, int] = {}
    for item in items:
        kind = item["kind"]
        if kind not in {"tool_selection", "equation_recovery"}:
            continue
        if per_kind.get(kind, 0) >= (args.limit or 0):
            continue
        per_kind[kind] = per_kind.get(kind, 0) + 1
        item = dict(item)
        item["prompt"] = dict(item["prompt"])
        item["prompt"]["question"] = f"{item['prompt']['question']}\n\n{SYSTEM}"
        selected.append(item)

    if args.provider == "ollama":
        metrics = evaluate_llm_items(selected, model=model_name, limit=None, timeout=args.timeout)
    else:
        metrics = evaluate_llm_items_with(
            selected,
            model=model_name,
            provider=args.provider,
            limit=None,
            timeout=args.timeout,
            prompt_suffix=" /no_think" if args.no_think else "",
        )
    metrics["dataset"] = str(dataset)
    metrics["provider"] = args.provider
    metrics["per_kind_limit"] = args.limit

    model_dir = Path(args.model)
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    _write_card(model_dir / "MODEL_CARD.md", model_name, metrics)
    print(json.dumps({"ok": not metrics["errors"], "metrics": metrics}, indent=2))
    return 0 if not metrics["errors"] else 1


def _card_model(model_dir: str) -> str | None:
    card = Path(model_dir) / "MODEL_CARD.md"
    if not card.exists():
        return None
    for line in card.read_text().splitlines():
        if line.startswith("- model:"):
            return line.split(":", 1)[1].strip()
    return None


def _default_model(provider: str) -> str:
    return {
        "ollama": "glm-5.3-flash",
        "nvidia": "nvidia/nemotron-3-ultra-550b-a55b",
        "gemini": "gemini-flash-latest",
        "ollama_local": "qwen3.5:4b",
    }[provider]


def _write_card(path: Path, model_name: str, metrics: dict) -> None:
    lines = [
        "# RSRC scientific-LLM baseline — model card",
        "",
        f"- model: {model_name}",
        f"- served_by: {metrics.get('provider', 'ollama')}",
        "- task: zero-shot scientific reasoning over RSRC-EVAL",
        f"- eval dataset: {metrics.get('dataset')}",
        f"- items evaluated: {metrics.get('items')}",
        f"- tool_call_validity: {metrics.get('tool_call_validity')}",
        f"- tool_action_accuracy: {metrics.get('tool_action_accuracy')}",
        f"- formulation_accuracy: {metrics.get('formulation_accuracy')}",
        "",
        "## Decision record",
        "",
        "- LoRA/QLoRA supervised fine-tuning (Sprint 6 task 3) requires TRL/PEFT and a",
        "  GPU host; neither is available in the current CPU-only environment, so the",
        "  trained baseline is deferred and the zero-shot baseline below is reported.",
        "- The evaluation harness is model-agnostic: point --model-name at any hosted",
        "  open model to reproduce or extend the benchmark.",
        "",
        "## Limitations",
        "",
        "- Zero-shot prompting only; no gradient updates were applied to the model.",
        "- Metrics are computed only over the bounded item sample recorded above.",
        "",
    ]
    if metrics.get("errors"):
        first_error = str(metrics["errors"][0])
        lines.extend(
            [
                "## Blocked runs",
                "",
                f"- {len(metrics['errors'])} request(s) failed; no metrics were fabricated.",
                f"- First error: {first_error}",
                "",
            ]
        )
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
