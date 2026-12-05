"""Evaluate policy baselines on held-out RSRC-EVAL transitions.

Usage (Sprint 6 exit gate):

    PYTHONPATH=src .venv/bin/python -m rsrc.training.evaluate_policy \
        --model artifacts/policy --dataset data/releases/rsrc-v0.1.0/eval \
        --train data/curated/policy.train.jsonl

Trains the behavior-cloning baseline (numpy softmax regression) if no model is
stored yet and ``--train`` is supplied, then scores rule, majority, and
behavior-cloning policies on the held-out transitions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rsrc.training.baselines import (
    evaluate_policy_model,
    train_behavior_cloning,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RSRC policy evaluation")
    parser.add_argument("--model", default="artifacts/policy", help="policy artifact directory")
    parser.add_argument("--dataset", required=True, help="directory with eval policy transitions")
    parser.add_argument("--train", default=None, help="training transitions (policy.train.jsonl)")
    args = parser.parse_args(argv)

    dataset = Path(args.dataset)
    transitions_path = dataset / "policy.jsonl"
    if not transitions_path.exists():
        print(json.dumps({"ok": False, "error": f"missing {transitions_path}"}))
        return 1
    transitions = [
        json.loads(line) for line in transitions_path.read_text().splitlines() if line.strip()
    ]

    model_dir = Path(args.model)
    model_path = model_dir / "policy.json"
    if not model_path.exists():
        if not args.train:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "error": f"no trained policy at {model_path}; pass --train to fit one",
                    }
                )
            )
            return 1
        train_path = Path(args.train)
        train_transitions = [
            json.loads(line) for line in train_path.read_text().splitlines() if line.strip()
        ]
        model = train_behavior_cloning(train_transitions)
        model_dir.mkdir(parents=True, exist_ok=True)
        model_path.write_text(json.dumps(model, indent=2, sort_keys=True) + "\n")

    decisions = _decision_map(dataset)
    metrics = evaluate_policy_model(model_dir, transitions, decisions)
    metrics["dataset"] = str(dataset)
    (model_dir / "policy_metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n"
    )
    _write_card(model_dir / "MODEL_CARD.md", metrics)
    print(json.dumps({"ok": True, "metrics": metrics}, indent=2))
    return 0


def _decision_map(dataset: Path) -> dict[str, str]:
    """Experiment-id -> evaluation decision, when an evaluation export exists."""
    decisions: dict[str, str] = {}
    for candidate in (dataset.parent / "evaluation.jsonl", dataset / "evaluation.jsonl"):
        if candidate.exists():
            for line in candidate.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                decision = row.get("decision")
                if isinstance(decision, dict):
                    decision = decision.get("decision")
                if decision:
                    decisions[str(row["experiment_id"])] = str(decision)
    return decisions


def _write_card(path: Path, metrics: dict) -> None:
    accuracy = metrics["action_accuracy"]
    lines = [
        "# RSRC policy baseline — model card",
        "",
        "- model: behavior_cloning_softmax (public state features, numpy)",
        "- feature_version: bc-features-1.0.0",
        f"- training_examples: {metrics.get('transitions')}",
        f"- action_accuracy: behavior_cloning={accuracy['behavior_cloning']}, "
        f"rule={accuracy['rule']}, majority={accuracy['majority']}",
        f"- invalid_action_rate: {metrics.get('invalid_action_rate')}",
        f"- discovery_success_rate: {metrics.get('discovery_success_rate')}",
        f"- eval dataset: {metrics.get('dataset')}",
        "",
        "## Decision record",
        "",
        "- Reinforcement learning on the transitions is out of scope for v0.1 by",
        "  specification; supervised behavior cloning is the strongest supervised",
        "  baseline trainable in a CPU-only environment.",
        "- The rule and majority baselines are reported alongside for calibration.",
        "",
        "## Limitations",
        "",
        "- The behavior-cloning policy imitates the recorded planner; it does not",
        "  explore beyond the recorded action distribution.",
        "",
    ]
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
