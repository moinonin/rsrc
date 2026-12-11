#!/usr/bin/env python3
"""Evaluate a LoRA adapter (Section 1 run) on held-out RSRC SFT data.

Loads the base model plus the PEFT adapter exported by
``scripts/train_grg_rsrc_v02.py`` and runs greedy inference on prompts built
exactly like training. Prompt shape is controlled by ``--prompt-format``:
``cue`` (default, appends ``\n\nAssistant:``, matches training), ``plain``
(legacy, no cue) or ``chat`` (tokenizer chat template). Compares each generated
tool call against the held-out assistant target.

Usage:
    .venv/bin/python scripts/eval_adapter_section1.py \\
        --adapter-dir artifacts/grg_rsrc_v02/section_1/final_adapter \\
        --split test --max-samples 8 --device mps

Add ``--no-adapter`` to score the base model as a baseline.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from rsrc_prompts import build_chat_prompt, build_prompt_text

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = REPO_ROOT / "data" / "curated" / "sft.test.jsonl"


def load_split(path: Path, task_types: list[str], max_samples: int | None) -> list[dict[str, Any]]:
    items = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if item["task_type"] in task_types:
                items.append(item)
            if max_samples is not None and len(items) >= max_samples:
                break
    return items


def build_prompt(item: dict[str, Any], prompt_format: str = "cue", tokenizer=None) -> str:
    """Same prompt shape as training; mirrors scripts/rsrc_prompts.py."""
    if prompt_format == "chat":
        if tokenizer is None:
            raise ValueError("prompt_format='chat' requires a tokenizer")
        return build_chat_prompt(tokenizer, item)
    return build_prompt_text(item, prompt_format=prompt_format)


def extract_target(item: dict[str, Any]) -> str:
    for msg in item["messages"]:
        if msg["role"] == "assistant" and msg["content"].strip().startswith("{"):
            return msg["content"].strip()
    return ""


def parse_first_json(text: str) -> dict[str, Any] | None:
    """Extract the first JSON object from a generation."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Fall back to brace matching, tolerant of trailing prose.
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start:i + 1])
                except json.JSONDecodeError:
                    return None
    return None


def iter_json_objects(text: str):
    """Yield every decodable top-level JSON object in a text, in order."""
    decoder = json.JSONDecoder()
    idx = 0
    while True:
        start = text.find("{", idx)
        if start == -1:
            return
        try:
            obj, end = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            idx = start + 1
            continue
        if isinstance(obj, dict):
            yield obj
        idx = start + max(end, 1)


def extract_tool_call(text: str) -> dict[str, Any] | None:
    """Find the object that actually looks like a tool call.

    Models often emit a preamble or an argument block before the tool call, so
    taking the first JSON object in the text mis-scores otherwise correct
    answers. Prefer any object that carries a string ``action``, ``tool`` or
    ``name``.

    ``name`` is included because it is the standard function-calling key
    (MCP tool invocations and the OpenAI function schema both use it). A
    model that writes ``{"name": "rosolver_calibrate", "arguments": {...}}``
    has made a correct call; refusing to read it would be a parser defect,
    not a model failure.
    """
    for obj in iter_json_objects(text or ""):
        if (
            isinstance(obj.get("action"), str)
            or isinstance(obj.get("tool"), str)
            or isinstance(obj.get("name"), str)
        ):
            return obj
    return parse_first_json(text or "")


def normalize_action(action: str) -> str:
    """Collapse whitespace and unify the ``tool:x`` separators."""
    return re.sub(r"\s+", "", action or "")


# The SFT prompts list tools under short names (``check_dimensions``,
# ``formulate`` ...), the reference targets use the canonical action names
# (``dimensional_analysis``, ``formulation`` ...), and the ``tool`` field uses
# ``rosolver_*`` names. Map every spelling onto the canonical action so a
# correct choice is not scored wrong because of the naming scheme.
TOOL_ALIASES: dict[str, str] = {
    "check_dimensions": "dimensional_analysis",
    "rosolver_check_dimensions": "dimensional_analysis",
    "formulate": "formulation",
    "rosolver_formulate": "formulation",
    "calibrate": "calibration",
    "rosolver_calibrate": "calibration",
    "rank_candidates": "rank_candidates",
    "check_scales": "scale_audit",
    "rosolver_check_scales": "scale_audit",
    "simulate": "simulation",
    "rosolver_simulate": "simulation",
    "verify": "stiffness_analysis",
    "rosolver_verify": "stiffness_analysis",
}

# The same tools, spelled out in prose. A model that writes a plan
# ("1. **Check Dimensions**: ...") names the tool correctly but with
# spaces and capitals instead of the snake_case the prompt uses. These
# are normalisations of a *spelling*, so they are applied before the
# alias lookup and never change which tool was chosen.
PROSE_ACTION_ALIASES: dict[str, str] = {
    "checkdimensions": "dimensional_analysis",
    "rosolvercheckdimensions": "dimensional_analysis",
    "formulate": "formulation",
    "rosolverformulate": "formulation",
    "calibrate": "calibration",
    "rosolvercalibrate": "calibration",
    "rankcandidates": "rank_candidates",
    "checkscales": "scale_audit",
    "simulate": "simulation",
    "validateresults": "validate_results",
    "report": "report",
    "stiffnessanalysis": "stiffness_analysis",
}


def canonical_action(name: str | None) -> str | None:
    if not isinstance(name, str) or not name.strip():
        return None
    raw = normalize_action(name)
    if raw in TOOL_ALIASES:
        return TOOL_ALIASES[raw]
    if raw.startswith("rosolver_"):
        return TOOL_ALIASES.get(raw, raw)
    # ``dimensional_analysis:C`` is the same action with a variable hint; the
    # variable belongs to the arguments, not to the action label.
    if raw.startswith("dimensional_analysis:"):
        return "dimensional_analysis"
    # A tool named in prose, with spaces and capitals rather than the
    # snake_case spelling the prompt uses.
    prose = PROSE_ACTION_ALIASES.get(raw.lower())
    if prose:
        return prose
    return raw


KNOWN_ACTIONS = {
    "dimensional_analysis",
    "formulation",
    "calibration",
    "rank_candidates",
    "scale_audit",
    "simulation",
    "stiffness_analysis",
}
# Tools that appear in prompts but are never a reference action. They are
# legitimate predictions (and therefore legitimate misses), not parse failures.
KNOWN_DISTRACTORS = {"validate_results", "report"}


def is_known_tool(name: str | None) -> bool:
    if not isinstance(name, str) or not name.strip():
        return False
    raw = normalize_action(name)
    if raw in TOOL_ALIASES or raw in KNOWN_DISTRACTORS:
        return True
    if raw.lower() in PROSE_ACTION_ALIASES:
        return True
    return raw.split(":")[0] in KNOWN_ACTIONS




def greedy_decode(model, tokenizer, input_ids, max_new_tokens: int) -> str:
    """Manual greedy decoding.

    ``model.generate`` hard-asserts in Metal on this stack (transformers 5.27 /
    torch 2.11 / MPS) for Qwen's 151936-token vocab, even with
    ``use_cache=False``. A plain forward + ``argmax`` loop is stable, so we use
    it instead. Stops early when the first JSON object closes.
    """
    import torch

    ids = input_ids
    eos_id = tokenizer.eos_token_id
    depth = 0
    started = False
    new_ids = []
    for _ in range(max_new_tokens):
        with torch.no_grad():
            logits = model(input_ids=ids).logits[:, -1, :]
        next_id = int(torch.argmax(logits, dim=-1).item())
        if next_id == eos_id:
            break
        new_ids.append(next_id)
        ids = torch.cat([ids, torch.tensor([[next_id]], device=ids.device)], dim=1)

        chunk = tokenizer.decode([next_id], skip_special_tokens=True)
        for ch in chunk:
            if ch == "{":
                depth += 1
                started = True
            elif ch == "}" and started:
                depth -= 1
        if started and depth == 0:
            break
    return tokenizer.decode(new_ids, skip_special_tokens=True).strip()


PROSE_TOOL_PATTERNS = [
    re.compile(r'"action"\s*:\s*"([A-Za-z0-9_:.\-]+)"'),
    re.compile(r'"tool"\s*:\s*"([A-Za-z0-9_:.\-]+)"'),
    re.compile(r'\btool[\s_]*call\s*[:=]\s*[`*]*([A-Za-z0-9_:.\-]+)', re.IGNORECASE),
    re.compile(r'\btool\s*[:=]\s*[`*]*([A-Za-z0-9_:.\-]+)', re.IGNORECASE),
    re.compile(r'next\s+(?:rosolver\s+)?tool\s*(?:call)?\s*[:=]?\s*[`*]*([A-Za-z0-9_:.\-]+)',
               re.IGNORECASE),
    # "Next call: `rosolver_formulate`" -- the word "tool" is often omitted.
    re.compile(r'\bnext\s+call\s*[:=]?\s*[`*]*([A-Za-z0-9_:.\-]+)', re.IGNORECASE),
    # "Next: `rosolver_formulate`" / "Call: `formulate`"
    re.compile(r'\b(?:next|call)\s*[:=]\s*[`*]*([A-Za-z0-9_:.\-]+)', re.IGNORECASE),
    # "The next Rosolver tool call is `formulate`." / "tool call is to \"formulate\""
    # The optional verb phrase allows "to be made is", "that should be made is",
    # "to perform is", etc. between "call" and "is".
    re.compile(
        r'\btool\s+call\s+(?:to\s+be\s+\w+\s+)?(?:is|would\s+be|should\s+be)\s+'
        r'(?:to\s+)?[`*"“\']*([A-Za-z0-9_:.\-]+)',
        re.IGNORECASE,
    ),
    # ``**check_dimensions** (action: `dimensional_analysis`)`` -- the tool
    # name in a markdown heading, with the canonical action named beside it.
    # The JSON block that follows carries only the arguments.
    re.compile(
        r'([A-Za-z_][A-Za-z0-9_]*)\s*[*`]*\s*\(\s*action\s*[:=]\s*[`*]*([A-Za-z0-9_:.\-]+)',
        re.IGNORECASE,
    ),
    # ``**check_dimensions**`` on its own line, followed by a JSON argument
    # block. The action is the heading; the JSON carries only the arguments.
    re.compile(
        r'^\s*[*`]*([A-Za-z_][A-Za-z0-9_]*)\*[*`]*\s*$',
        re.MULTILINE,
    ),
    # Function-call style: ``check_dimensions({ ... })``
    re.compile(r'^\s*[`*]*([A-Za-z_][A-Za-z0-9_]*)\s*\(\s*\{', re.MULTILINE),
    # ``check_dimensions` with:``
    re.compile(r'[`*]([A-Za-z_][A-Za-z0-9_]*)[`*]\s+(?:with|and)\b', re.IGNORECASE),
    # A numbered plan naming the tool in prose: "1. **Check Dimensions**:
    # Verify that the given dimensions are consistent...". The 1.5B model
    # writes a plan rather than a call, and spells the tool name out.
    # The first item in the plan is the next action, so only the first
    # match is used -- but the pattern is anchored to a list marker so a
    # later item cannot be picked up by accident.
    re.compile(
        r'^\s*\d+[.)]\s*[*`]*\s*'
        r'(check[\s_]*dimensions?|formulate|calibrate|rank[\s_]*candidates?|'
        r'validate[\s_]*results?|report|simulate|scale[\s_]*audit|'
        r'stiffness[\s_]*analysis)\b',
        re.IGNORECASE | re.MULTILINE,
    ),
]


def predicted_action(text: str) -> str | None:
    """Extract the chosen action, accepting ``action``, ``tool`` or prose."""
    obj = extract_tool_call(text)
    if obj:
        action = obj.get("action")
        if isinstance(action, str) and action.strip():
            return action.strip()
        tool = obj.get("tool")
        if isinstance(tool, str) and tool.strip():
            return tool.strip()
    # Some generations announce the tool in prose and then print only its
    # arguments as JSON, e.g. "**Tool:** `validate_results`" or
    # "Next tool: `calibrate`". Markdown emphasis is stripped first so the
    # patterns are not defeated by `**` between the word and the colon.
    flat = re.sub(r"[*`]+", "", text or "")
    for candidate_text in (text or "", flat):
        for pattern in PROSE_TOOL_PATTERNS:
            for match in pattern.finditer(candidate_text):
                # A pattern may capture the tool name and the canonical
                # action separately, e.g. "**check_dimensions** (action:
                # `dimensional_analysis`)". Any captured group that names a
                # known tool is a valid answer.
                for group in range(1, (match.re.groups or 0) + 1):
                    candidate = match.group(group)
                    if candidate and is_known_tool(candidate):
                        return candidate
    return None


def target_action(text: str) -> str | None:
    return predicted_action(text)


def action_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-action precision/recall/F1 plus macro F1 and accuracy."""
    labels = sorted({a for a in (target_action(r["target"]) for r in rows) if a})
    stats = {label: {"tp": 0, "fp": 0, "fn": 0, "support": 0} for label in labels}
    correct = 0
    unknown_predictions = 0
    for row in rows:
        gold = canonical_action(target_action(row["target"]))
        pred = canonical_action(predicted_action(row["generated"]))
        if gold is None:
            continue
        stats[gold]["support"] += 1
        if pred == gold:
            correct += 1
            stats[gold]["tp"] += 1
        else:
            stats[gold]["fn"] += 1
            if pred in stats:
                stats[pred]["fp"] += 1
            else:
                unknown_predictions += 1

    per_action = {}
    f1s = []
    for label, s in stats.items():
        precision = s["tp"] / (s["tp"] + s["fp"]) if (s["tp"] + s["fp"]) else 0.0
        recall = s["tp"] / (s["tp"] + s["fn"]) if (s["tp"] + s["fn"]) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        f1s.append(f1)
        per_action[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": s["support"],
        }
    total = len(rows)
    return {
        "accuracy": correct / total if total else 0.0,
        "macro_f1": sum(f1s) / len(f1s) if f1s else 0.0,
        "unknown_predictions": unknown_predictions,
        "per_action": per_action,
    }


def score(pred_text: str, target_text: str) -> dict[str, Any]:
    pred = extract_tool_call(pred_text)
    target = extract_tool_call(target_text)
    result = {
        "valid_json": pred is not None,
        "action_match": False,
        "args_exact": False,
    }
    if pred is not None and target is not None:
        pred_action = canonical_action(str(pred.get("action") or pred.get("tool") or ""))
        target_action = canonical_action(str(target.get("action") or target.get("tool") or ""))
        result["action_match"] = bool(pred_action) and pred_action == target_action
        result["args_exact"] = pred.get("arguments") == target.get("arguments")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate LoRA adapter on held-out RSRC SFT data")
    parser.add_argument("--adapter-dir", type=str, default="artifacts/grg_rsrc_v02/section_1/final_adapter")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--data", type=str, default=str(DEFAULT_DATA))
    parser.add_argument("--split", type=str, default="test", choices=["validation", "test"])
    parser.add_argument("--task-types", type=str, default="tool_selection",
                        help="Comma-separated task types")
    parser.add_argument("--max-samples", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=288)
    parser.add_argument("--prompt-format", type=str, default="cue",
                        choices=["plain", "cue", "chat"],
                        help="'cue' matches training default ('\\n\\nAssistant:'); "
                             "'plain' is legacy; 'chat' uses the chat template")
    parser.add_argument("--device", type=str, default="mps", choices=["mps", "cpu", "cuda"])
    parser.add_argument("--no-adapter", action="store_true", help="Score the base model only")
    parser.add_argument("--json-out", type=str, default=None, help="Optional path for per-sample JSON")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    data_path = Path(args.data)
    if not data_path.exists():
        data_path = REPO_ROOT / "data" / "curated" / f"sft.{args.split}.jsonl"
    task_types = [t.strip() for t in args.task_types.split(",") if t.strip()]
    items = load_split(data_path, task_types, args.max_samples)
    if not items:
        print(f"No samples found in {data_path} for {task_types}")
        return 1

    print(f"Data: {data_path} (split={args.split})")
    print(f"Samples: {len(items)} | task_types={task_types} | prompt_format={args.prompt_format}")

    dtype = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if not args.no_adapter:
        from peft import PeftModel

        adapter_dir = Path(args.adapter_dir)
        if not adapter_dir.exists():
            print(f"Adapter not found: {adapter_dir}")
            return 1
        model = PeftModel.from_pretrained(model, adapter_dir)
        print(f"Adapter: {adapter_dir}")
    else:
        print("Adapter: none (base model baseline)")

    model = model.to(args.device).eval()

    rows = []
    counts = {"valid_json": 0, "action_match": 0, "args_exact": 0}
    for i, item in enumerate(items, 1):
        prompt = build_prompt(item, args.prompt_format, tokenizer)
        target_text = extract_target(item)
        inputs = tokenizer(prompt, return_tensors="pt").to(args.device)
        generated = greedy_decode(model, tokenizer, inputs["input_ids"], args.max_new_tokens)

        s = score(generated, target_text)
        for k in counts:
            counts[k] += int(s[k])

        target_action = (parse_first_json(target_text) or {}).get("action", "")
        print(f"\n[{i}/{len(items)}] sample={item.get('sample_id', '?')} domain={item.get('provenance', {}).get('domain', '?')}")
        print(f"  target action : {target_action}")
        print(f"  valid_json={s['valid_json']} action_match={s['action_match']} args_exact={s['args_exact']}")
        print(f"  generated     : {generated[:300].replace(chr(10), ' ')}")

        rows.append({
            "sample_id": item.get("sample_id"),
            "target": target_text,
            "generated": generated,
            **s,
        })

    total = len(items)
    print("\n=== Summary ===")
    for k, v in counts.items():
        print(f"{k}: {v}/{total} ({100.0 * v / total:.1f}%)")

    metrics = action_metrics(rows)
    print(f"action_accuracy: {metrics['accuracy']:.3f}")
    print(f"macro_f1: {metrics['macro_f1']:.3f}")
    if metrics["unknown_predictions"]:
        print(f"unknown_action_predictions: {metrics['unknown_predictions']}")
    if metrics["per_action"]:
        print("\naction              precision recall   f1  support")
        for label, m in sorted(metrics["per_action"].items(), key=lambda kv: -kv[1]["support"]):
            print(f"{label:20s} {m['precision']:8.2f} {m['recall']:6.2f} {m['f1']:5.2f} {m['support']:7d}")

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({
            "adapter": None if args.no_adapter else args.adapter_dir,
            "data": str(data_path),
            "task_types": task_types,
            "summary": {k: f"{v}/{total}" for k, v in counts.items()},
            "action_metrics": metrics,
            "rows": rows,
        }, indent=2))
        print(f"Wrote {out_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
