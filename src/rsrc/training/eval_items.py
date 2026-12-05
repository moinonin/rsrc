"""Build RSRC-EVAL items from held-out family experiments.

RSRC-EVAL is the isolated benchmark: its families never appear in any training
export, and items may reference ground truth because only the evaluation
harness reads them. Item kinds cover equation recovery, parameter recovery,
tool selection, verification interpretation, and robustness (adversarial
observation scenarios).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from rsrc.training.prompts import problem_text, redact_arguments, summarize_result

ROBUSTNESS_SCENARIOS = {"noise_high", "outliers", "hard"}


def build_eval_items(
    record: dict[str, Any],
    events: list[dict[str, Any]],
    ground_truth: dict[str, Any],
    evaluation: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    scenario = str(record["metadata"].get("scenario", "baseline"))
    family = str(record["seed_id"])
    observations_ref = str(record["problem"]["observations_ref"])

    items.append(
        _item(
            record,
            "equation_recovery",
            "Recover the governing relationship. State the equation with unknown "
            "parameters symbolic, then describe how you would estimate them from "
            "the observations.",
            {"equation": ground_truth["equation"], "method": ground_truth.get("method")},
            family,
            scenario,
            robust=scenario in ROBUSTNESS_SCENARIOS,
        )
    )

    calibration = next(
        (
            event
            for event in events
            if event.get("label") in {"calibration", "rank_candidates"} and event.get("ok")
        ),
        None,
    )
    if calibration is not None:
        result = (calibration.get("result") or {}).get("result") or {}
        reference: dict[str, Any] = {
            "true_parameters": ground_truth.get("true_parameters", {}),
        }
        if result.get("calibrated_equation"):
            reference["calibrated_equation"] = result["calibrated_equation"]
        metrics = (calibration.get("result") or {}).get("metadata", {}).get("metrics") or {}
        reference["r2"] = metrics.get("r2")
        items.append(
            _item(
                record,
                "parameter_recovery",
                "Estimate the unknown parameters from the observations and report "
                "the fit quality with uncertainties.",
                reference,
                family,
                scenario,
                robust=scenario in ROBUSTNESS_SCENARIOS,
            )
        )

    for index, event in enumerate(events):
        arguments = redact_arguments(event.get("arguments", {}), observations_ref)
        items.append(
            _item(
                record,
                "tool_selection",
                "Choose the next Rosolver tool call for this problem state.",
                {
                    "tool": event.get("tool"),
                    "action": event.get("label"),
                    "arguments": arguments,
                },
                family,
                scenario,
                robust=scenario in ROBUSTNESS_SCENARIOS,
                index=index,
            )
        )

    verification = next(
        (
            event
            for event in events
            if event.get("label", "").startswith("verification_")
        ),
        None,
    )
    if verification is not None:
        items.append(
            _item(
                record,
                "verification_interpretation",
                "Interpret this verification result. What does it establish about "
                "the model or the numerics, and what limitation remains?",
                summarize_result(verification, observations_ref),
                family,
                scenario,
                robust=scenario in ROBUSTNESS_SCENARIOS,
            )
        )

    if evaluation:
        items.append(
            _item(
                record,
                "decision_review",
                "Given the recorded evidence, decide whether the discovered model "
                "should be accepted, rejected, or reported as inconclusive. Justify.",
                {
                    "decision": evaluation.get("decision", {}),
                    "calibration": {
                        key: value
                        for key, value in evaluation.get("calibration", {}).items()
                        if key in {"r2", "rmse", "converged"}
                    },
                },
                family,
                scenario,
                robust=scenario in ROBUSTNESS_SCENARIOS,
            )
        )
    return items


def _item(
    record: dict[str, Any],
    kind: str,
    question: str,
    reference: dict[str, Any],
    family: str,
    scenario: str,
    *,
    robust: bool = False,
    index: int | None = None,
) -> dict[str, Any]:
    experiment_id = str(record["experiment_id"])
    digest = hashlib.sha256(f"{experiment_id}|{kind}|{index}".encode()).hexdigest()[:10]
    return {
        "item_id": f"rsrc-eval-{digest}",
        "kind": kind,
        "family": family,
        "experiment_id": experiment_id,
        "scenario": scenario,
        "robustness": robust,
        "prompt": {
            "problem": problem_text(record),
            "question": question,
        },
        "reference": reference,
        "provenance": {
            "domain": record["metadata"]["domain"],
            "difficulty": record["metadata"]["difficulty"],
            "observations_ref": record["problem"]["observations_ref"],
        },
    }


def _dump(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))
