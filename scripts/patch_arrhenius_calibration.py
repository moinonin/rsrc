#!/usr/bin/env python3
"""Patch the Arrhenius calibration target to the centred (identifiable) form.

The Arrhenius law ``k = A*exp(-Ea/(R*T))`` is structurally unidentifiable in
``(A, Ea, R)``: in log space it is ``ln k = ln A - (Ea/R)/T``, a rank-2 design
matrix for any data, so ``Ea`` and ``R`` can never be separated from ``k(T)``
observations alone. The evaluator correctly returns ``inconclusive`` for
those calibrations, which caps the multi-step arms at 8/12 experiments.

The fix (``docs/REFS.md``) is to recentre the parameterisation on a reference
temperature near the middle of the observed range::

    k(T) = k_ref * exp[-B * (1/T - 1/T_ref)],    B = Ea/R

with the standard pre-exponential factor recovered afterwards as
``A = k_ref * exp(B / T_ref)``. This drops the parameter correlation from
0.9855 to 0.4979 and the condition number from 11.7 to 1.73, and the real
``rosolver_calibrate`` tool reports ``statistically_supported``.

This script rewrites the *curriculum* so the model is asked for the
identifiable form. It changes the assistant target and the prompt's
``variables`` block, so the prompt and the label stay consistent.

What it does NOT do: touch the evaluator, the thresholds, or any non-Arrhenius
item. The evaluator's refusal was correct.

Usage:
    .venv/bin/python scripts/patch_arrhenius_calibration.py \
        --split data/curated/sft.test.jsonl \
        --out data/curated/sft.test.arrhenius_centred.jsonl

    # patch every split at once
    .venv/bin/python scripts/patch_arrhenius_calibration.py --all

    # preview only
    .venv/bin/python scripts/patch_arrhenius_calibration.py --dry-run
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
SRC_DIR = REPO_ROOT / "src"
if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# The Arrhenius law only: other seed families are left untouched.
ARRHENIUS_SEED_PREFIX = "arrhenius"

# Symbols that the centred form replaces.
OLD_PARAMETER_SYMBOLS = {"A", "Ea", "R"}


def find_observation_table(data_root: Path, ref: str) -> Path | None:
    """Locate an observation table by its corpus-relative reference."""
    direct = data_root / ref
    if direct.exists():
        return direct
    matches = sorted(data_root.glob(f"**/{Path(ref).name}"))
    return matches[0] if matches else None


def reference_temperature(data_root: Path, observations_ref: str) -> float | None:
    """Mean of the observed temperature range (the centring reference)."""
    table_path = find_observation_table(data_root, observations_ref)
    if table_path is None:
        return None
    columns = pq.read_table(table_path).to_pydict()
    if "T" not in columns:
        return None
    temperatures = np.asarray(columns["T"], dtype=float)
    if temperatures.size == 0:
        return None
    return float(np.mean(temperatures))


def split_jsonl_user_message(item: dict[str, Any]) -> tuple[str, dict[str, Any], str]:
    """Split a curated user message into (head, problem_payload, tail).

    The message is ``Problem:\\n{json}\\n\\nActions already taken:\\n[...]

    Choose the next Rosolver tool call and provide its arguments.``
    """
    user = next((m["content"] for m in item["messages"] if m["role"] == "user"), "")
    start = user.find("{")
    if start == -1:
        raise ValueError(f"item {item.get('sample_id')} has no JSON problem block")
    payload, end = json.JSONDecoder().raw_decode(user[start:])
    head = user[:start]
    tail = user[start + end:]
    return head, payload, tail


def centred_target(
    arguments: dict[str, Any],
    t_ref: float,
) -> dict[str, Any]:
    """Build the centred calibration call from the 3-parameter one."""
    equation = f"k = k_ref*exp(-B*(1/T - 1/{t_ref:.4f}))"
    return {
        "action": "calibration",
        "arguments": {
            "bounds": {"k_ref": [100.0, 10000.0], "B": [1.0, 5000.0]},
            "data": arguments.get("data"),
            "equation": equation,
            "free_params": ["k_ref", "B"],
            "missing_policy": "raise",
            "mode": "single",
            "target": arguments.get("target", "k"),
        },
    }


def centred_variables(payload: dict[str, Any], t_ref: float) -> dict[str, Any]:
    """Rewrite the prompt's parameter block to the centred vocabulary.

    ``A``/``Ea``/``R`` are replaced by ``k_ref`` (the rate constant at
    ``T_ref``) and ``B = Ea/R``. The problem description is updated so the
    prompt still states what is being recovered, and the observations
    reference is left untouched.
    """
    payload = json.loads(json.dumps(payload))
    variables = payload.get("variables") or []

    new_variables = []
    for variable in variables:
        symbol = str(variable.get("symbol") or variable.get("name") or "")
        if symbol == "A":
            new_variables.append({
                "bounds": {"lower": 100.0, "upper": 10000.0},
                "description": (
                    f"Rate constant at the reference temperature "
                    f"T_ref = {t_ref:.4f} K; the pre-exponential factor is "
                    f"A = k_ref*exp(B/T_ref)"
                ),
                "name": "k_ref",
                "role": "parameter",
                "symbol": "k_ref",
                "unit": "1/s",
            })
        elif symbol == "Ea":
            new_variables.append({
                "bounds": {"lower": 1.0, "upper": 5000.0},
                "description": (
                    "Scaled activation energy B = Ea/R, the only identifiable "
                    "combination of Ea and R from rate-vs-temperature data"
                ),
                "name": "B",
                "role": "parameter",
                "symbol": "B",
                "unit": "K",
            })
        elif symbol == "R":
            # R is no longer a free parameter: it is folded into B.
            continue
        else:
            new_variables.append(variable)

    payload["variables"] = new_variables
    payload["constraints"] = [
        c for c in (payload.get("constraints") or [])
        if not any(old in c for old in ("A > 0", "Ea > 0", "R"))
    ] + ["k_ref > 0", "B > 0"]
    payload["description"] = (
        "Recover the rate constant at a reference temperature and the scaled "
        "activation energy B = Ea/R from temperature and rate observations. "
        "Ea and R are not separately identifiable from rate-vs-temperature "
        "data, so they are not fitted directly."
    )
    payload["reference_temperature"] = {
        "symbol": "T_ref",
        "value": round(t_ref, 4),
        "unit": "K",
    }
    return payload


def patch_item(
    item: dict[str, Any],
    data_root: Path,
) -> tuple[dict[str, Any], str | None]:
    """Patch one curated item. Returns (item, note).

    The prompt's ``variables`` block is rewritten on *every* Arrhenius item,
    not only the calibration one: the trajectory's items are consecutive
    states of the same experiment and each carries its own copy of the
    problem block. If only the calibration item were rewritten, the model
    would still see ``A``/``Ea``/``R`` in the prompt at the calibration step
    and would reproduce the old 3-parameter call.

    The assistant target is rewritten only on the calibration item.
    """
    provenance = item.get("provenance") or {}
    seed_id = str(provenance.get("seed_id") or "")
    if not seed_id.startswith(ARRHENIUS_SEED_PREFIX):
        return item, None

    assistant = next(
        (m for m in item["messages"] if m["role"] == "assistant"), None
    )
    if assistant is None:
        return item, "no assistant target"
    try:
        target = json.loads(assistant["content"])
    except json.JSONDecodeError:
        return item, "assistant target is not JSON"

    head, payload, tail = split_jsonl_user_message(item)
    observations_ref = str(payload.get("observations_ref") or "")
    t_ref = reference_temperature(data_root, observations_ref)
    if t_ref is None:
        return item, f"no observation table for {observations_ref}"

    patched = json.loads(json.dumps(item))
    new_payload = centred_variables(payload, t_ref)

    is_calibration = target.get("action") == "calibration"
    if is_calibration:
        new_target = centred_target(target.get("arguments") or {}, t_ref)

    for message in patched["messages"]:
        if message["role"] == "assistant":
            if is_calibration:
                message["content"] = json.dumps(new_target, sort_keys=True)
        elif message["role"] == "user":
            message["content"] = (
                head + json.dumps(new_payload, indent=2, sort_keys=True) + tail
            )
    patched["provenance"] = dict(provenance)
    patched["provenance"]["arrhenius_centred"] = True
    patched["provenance"]["reference_temperature"] = round(t_ref, 4)
    return patched, ("calibration" if is_calibration else "prompt")


def patch_file(path: Path, data_root: Path, dry_run: bool) -> tuple[int, int]:
    items = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    patched_items: list[dict[str, Any]] = []
    changed_prompts = 0
    changed_targets = 0
    for item in items:
        patched, note = patch_item(item, data_root)
        if note == "calibration":
            changed_targets += 1
            changed_prompts += 1
        elif note == "prompt":
            changed_prompts += 1
        patched_items.append(patched)

    if not dry_run:
        out = path.with_name(path.stem + ".arrhenius_centred" + path.suffix)
        out.write_text(
            "".join(json.dumps(item, sort_keys=True) + "\n" for item in patched_items)
        )
        print(
            f"wrote {out} ({changed_targets} calibration target(s) centred, "
            f"{changed_prompts} prompt(s) rewritten)"
        )
    else:
        print(
            f"{path}: would centre {changed_targets} calibration target(s) "
            f"and rewrite {changed_prompts} prompt(s)"
        )
    return changed_targets, len(items)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Patch Arrhenius calibration targets to the centred (identifiable) form"
    )
    parser.add_argument("--split", type=str, default="data/curated/sft.test.jsonl",
                        help="curated split to patch")
    parser.add_argument("--out", type=str, default=None,
                        help="output path (default: <split>.arrhenius_centred.jsonl)")
    parser.add_argument("--data-root", type=str, default="data",
                        help="dataset root for observation tables")
    parser.add_argument("--all", action="store_true",
                        help="patch every curated split")
    parser.add_argument("--dry-run", action="store_true",
                        help="report what would change, write nothing")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    if not data_root.is_dir():
        print(f"error: data root not found: {data_root}", file=sys.stderr)
        return 1

    paths: list[Path] = []
    if args.all:
        paths = sorted((data_root / "curated").glob("sft.*.jsonl"))
    else:
        paths = [Path(args.split)]

    if not paths:
        print("error: no curated splits found", file=sys.stderr)
        return 1

    total_changed = 0
    total_items = 0
    for path in paths:
        if not path.exists():
            print(f"error: split not found: {path}", file=sys.stderr)
            return 1
        changed, n_items = patch_file(path, data_root, args.dry_run)
        total_changed += changed
        total_items += n_items

    print(f"total: {total_changed}/{total_items} calibration targets centred")
    if total_changed:
        print(
            "Next: re-run the affected arms against the patched split, e.g.\n"
            "  .venv/bin/python scripts/benchmark_rsrc.py --backend local \\\n"
            "    --model Qwen/Qwen2.5-Coder-1.5B-Instruct \\\n"
            "    --adapter artifacts/sft_full_pure/final_adapter --split test \\\n"
            "    --prompt-format chat --agent-loop --max-steps 6 \\\n"
            "    --data data/curated/sft.test.arrhenius_centred.jsonl \\\n"
            "    --out artifacts/bench_agent_sft_centred.jsonl"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
