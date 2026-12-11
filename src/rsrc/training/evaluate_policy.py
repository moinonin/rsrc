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
from rsrc.training.system_one import (
    SystemOnePolicy,
    evaluate_system_one,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RSRC policy evaluation")
    parser.add_argument("--model", default="artifacts/policy", help="policy artifact directory")
    parser.add_argument("--dataset", required=True, help="directory with eval policy transitions")
    parser.add_argument("--train", default=None, help="training transitions (policy.jsonl)")
    parser.add_argument(
        "--val", default=None, help="optional validation transitions for temperature calibration"
    )
    parser.add_argument(
        "--arch",
        choices=["bc", "system_one"],
        default="bc",
        help="policy architecture: 'bc' (linear baseline) or 'system_one' (leak-free 2-layer MLP)",
    )
    parser.add_argument(
        "--bc-baseline",
        default=None,
        help="optional path to policy.json to compare alongside --arch system_one",
    )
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
    decisions = _decision_map(dataset)

    if args.arch == "system_one":
        sys1_path = model_dir / "system_one.json"
        if not sys1_path.exists():
            if not args.train:
                print(
                    json.dumps(
                        {
                            "ok": False,
                            "error": f"no trained System One policy at {sys1_path}; pass --train to fit one",
                        }
                    )
                )
                return 1
            train_transitions = [
                json.loads(line)
                for line in Path(args.train).read_text().splitlines()
                if line.strip()
            ]
            val_transitions = (
                [
                    json.loads(line)
                    for line in Path(args.val).read_text().splitlines()
                    if line.strip()
                ]
                if args.val and Path(args.val).exists()
                else None
            )
            policy = SystemOnePolicy.train(
                train_transitions, val_transitions=val_transitions
            )
            policy.save(sys1_path)
        else:
            policy = SystemOnePolicy.load(sys1_path)

        bc_model = None
        if args.bc_baseline and Path(args.bc_baseline).exists():
            bc_p = Path(args.bc_baseline)
            if bc_p.is_dir():
                bc_p = bc_p / "policy.json"
            if bc_p.exists():
                bc_model = json.loads(bc_p.read_text())

        metrics = evaluate_system_one(
            policy, transitions, bc_model=bc_model, decisions=decisions
        )
        metrics["dataset"] = str(dataset)
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / "system_one_metrics.json").write_text(
            json.dumps(metrics, indent=2, sort_keys=True) + "\n"
        )
        _write_system_one_card(model_dir / "MODEL_CARD.md", metrics)
        print(json.dumps({"ok": True, "metrics": metrics}, indent=2))
        return 0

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


def _write_system_one_card(path: Path, metrics: dict) -> None:
    acc = metrics["action_accuracy"]
    bc_part = f", behavior_cloning={acc['behavior_cloning']}" if "behavior_cloning" in acc else ""
    model_info = metrics.get("model", {})
    lines = [
        "# Rosolo System One Discovery Policy — Model Card",
        "",
        f"- model: {model_info.get('model', 'system_one_mlp')} (2-layer ReLU MLP, pure NumPy)",
        f"- feature_version: {model_info.get('feature_version', 'sys1-mlp-1.0.0')}",
        f"- budget_used: {model_info.get('budget_used', False)} (budget_invariance_rate={metrics.get('budget_invariance_rate')})",
        f"- training_transitions: {model_info.get('training_transitions')} ({model_info.get('training_rows_with_stop')} rows incl. terminal stop)",
        f"- eval_transitions: {metrics.get('transitions')} ({metrics.get('dataset')})",
        f"- action_accuracy: system_one={acc['system_one']}, rule={acc['rule']}, majority={acc['majority']}{bc_part}",
        f"- macro_f1: {metrics.get('macro_f1')}",
        f"- terminal_stop_accuracy: {metrics.get('terminal_stop_accuracy')}",
        f"- expected_calibration_error: {metrics.get('expected_calibration_error')}",
        f"- invalid_action_rate: {metrics.get('invalid_action_rate')}",
        f"- discovery_success_rate: {metrics.get('discovery_success_rate')}",
        f"- inference_latency_ms_mean: {metrics.get('inference_latency_ms_mean')} ms",
        "",
        "## Capabilities & Architecture",
        "",
        "- Predicts canonical next computational actions + explicit terminal `stop` from leak-free",
        "  public state (variable-role signature, remaining dimensional/grid checks, action history,",
        "  warning/failure flags, R^2 progress, domain).",
        "- Never reads `state['budget']` or `state['terminal']`, preventing offline trajectory-length leakage.",
        "- Emits calibrated confidence, normalized Shannon entropy, and `escalate_to_system_two`",
        "  directives when calibration is non-identifiable (`Warning`), a tool call fails, or confidence drops.",
        "",
    ]
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
