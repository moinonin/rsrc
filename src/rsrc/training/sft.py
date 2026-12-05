"""Build RSRC-SFT examples from canonical experiments and recorded trajectories."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from rsrc.schemas.models import SFTRecord
from rsrc.training.prompts import (
    interpretation_answer,
    problem_text,
    redact_arguments,
    reporting_answer,
    result_interpretation_answer,
    summarize_result,
)

SYSTEM_PROMPT = (
    "You are a scientific reasoning assistant. Use only the supplied problem and "
    "observations. Perform dimensional analysis and numerical work through Rosolver "
    "tools, and never present an unverified hypothesis as a confirmed law."
)


def build_sft(
    record: dict[str, Any],
    events: list[dict[str, Any]],
    ground_truth: dict[str, Any],
) -> list[SFTRecord]:
    samples: list[SFTRecord] = []
    problem = problem_text(record)
    observations_ref = record["problem"]["observations_ref"]

    samples.append(
        _sample(
            record,
            0,
            "problem_interpretation",
            "Analyze the problem. List every variable with its role and unit, then state "
            "what must be inferred from the observations.",
            interpretation_answer(record),
            {"variables": len(record["problem"]["variables"])},
        )
    )

    samples.append(
        _sample(
            record,
            1,
            "mathematical_formulation",
            "Propose the governing mathematical relationship. Keep unknown parameters "
            "symbolic and respect the declared units.",
            ground_truth["equation"],
            {"equation": ground_truth["equation"]},
        )
    )

    for index, event in enumerate(events):
        history = [{"action": item["label"], "status": item["status"]} for item in events[:index]]
        state = _state_text(problem, history)
        arguments = redact_arguments(event.get("arguments", {}), observations_ref)
        call = {"tool": event["tool"], "action": event["label"], "arguments": arguments}
        samples.append(
            _sample(
                record,
                10 + index,
                "tool_selection",
                f"{state}\n\nChoose the next Rosolver tool call and provide its arguments.",
                json.dumps(call, indent=2, sort_keys=True),
                {"tool": event["tool"], "action": event["label"]},
            )
        )

        summary = summarize_result(event, observations_ref)
        samples.append(
            _sample(
                record,
                100 + index,
                "result_interpretation",
                "Interpret this Rosolver result. Report the status, the scientific "
                "meaning, and any limitation.\n\n"
                + json.dumps(summary, indent=2, sort_keys=True),
                result_interpretation_answer(summary),
                {"status": event["status"]},
            )
        )

        if not event.get("ok", False):
            samples.append(
                _sample(
                    record,
                    200 + index,
                    "failure_diagnosis",
                    "The previous Rosolver action failed. Diagnose the most likely cause "
                    "and state the next corrective action.\n\n"
                    + json.dumps(
                        {"action": event["label"], "error": event.get("error")},
                        indent=2,
                        sort_keys=True,
                    ),
                    "The action failed explicitly. Do not treat the output as evidence; "
                    f"inspect the error ({event.get('error')}), correct the arguments or "
                    "model, and retry only after the inconsistency is resolved.",
                    {"failed": True},
                )
            )

    samples.append(
        _sample(
            record,
            300,
            "scientific_reporting",
            "Write a concise scientific report covering the problem, the analysis, the "
            "verification evidence, and the limits of the conclusion.",
            reporting_answer(record, events),
            {"actions": len(events)},
        )
    )
    return samples


def _state_text(problem: str, history: list[dict[str, str]]) -> str:
    return (
        "Problem:\n"
        f"{problem}\n\n"
        "Actions already taken:\n"
        f"{json.dumps(history, indent=2)}"
    )


def _sample(
    record: dict[str, Any],
    index: int,
    task_type: str,
    user: str,
    assistant: str,
    labels: dict[str, Any],
) -> SFTRecord:
    sample_id = _sample_id(record["experiment_id"], task_type, index)
    return SFTRecord(
        sample_id=sample_id,
        task_type=task_type,  # type: ignore[arg-type]
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        labels=labels,
        provenance={
            "experiment_id": record["experiment_id"],
            "seed_id": record["seed_id"],
            "domain": record["metadata"]["domain"],
            "difficulty": record["metadata"]["difficulty"],
            "trajectory_ref": record.get("trajectory", [{}])[0].get("result_ref", "").split("#")[0]
            if record.get("trajectory")
            else "",
        },
    )


def _sample_id(experiment_id: str, task_type: str, index: int) -> str:
    digest = hashlib.sha256(f"{experiment_id}|{task_type}|{index}".encode()).hexdigest()[:10]
    return f"rsrc-sft-{digest}"
