"""Deterministic prompt and summary helpers for corpus extraction."""

from __future__ import annotations

import json
from typing import Any

MAX_LIST = 8


def problem_text(record: dict[str, Any]) -> str:
    problem = record["problem"]
    variables = []
    for variable in problem["variables"]:
        entry = {
            "name": variable["name"],
            "symbol": variable.get("symbol", variable["name"]),
            "role": variable["role"],
            "unit": variable.get("unit", "1"),
            "description": variable.get("description", ""),
        }
        if variable.get("domain"):
            entry["domain"] = variable["domain"]
        if variable.get("bounds"):
            entry["bounds"] = variable["bounds"]
        variables.append(entry)
    payload = {
        "domain": record["metadata"]["domain"],
        "description": problem["description"],
        "variables": variables,
        "assumptions": problem.get("known_assumptions", []),
        "constraints": problem.get("constraints", []),
        "observations_ref": problem["observations_ref"],
        "available_tools": problem.get("available_tools", []),
    }
    return json.dumps(payload, indent=2, sort_keys=True)


def redact_arguments(arguments: dict[str, Any], observations_ref: str) -> dict[str, Any]:
    cleaned = _redact(arguments, observations_ref)
    assert isinstance(cleaned, dict)
    return cleaned


def _redact(value: Any, observations_ref: str) -> Any:
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if key == "data":
                out[key] = {"$ref": observations_ref}
            else:
                out[key] = _redact(item, observations_ref)
        return out
    if isinstance(value, list):
        if len(value) > MAX_LIST:
            numbers = [float(item) for item in value if isinstance(item, (int, float))]
            summary: dict[str, Any] = {"n": len(value)}
            if numbers:
                summary.update(
                    {"first": numbers[0], "last": numbers[-1], "min": min(numbers), "max": max(numbers)}
                )
            return {"$summary": summary}
        return [_redact(item, observations_ref) for item in value]
    return value


def summarize_result(event: dict[str, Any], observations_ref: str) -> dict[str, Any]:
    """Compact, public summary of a Rosolver result."""
    result = event.get("result") or {}
    summary: dict[str, Any] = {"status": event.get("status"), "tool": event.get("tool")}

    check = result.get("equation_check")
    if isinstance(check, dict):
        summary["dimensionally_consistent"] = check.get("consistent")
        summary["lhs_dimension"] = check.get("lhs_dimension")
        summary["rhs_dimension"] = check.get("rhs_dimension")

    if "primary_equation" in result:
        summary["primary_equation"] = result["primary_equation"]
        summary["n_candidates"] = len(result.get("candidates", []))

    inner = result.get("result")
    if isinstance(inner, dict):
        if "params" in inner:
            summary["parameters"] = inner["params"]
        for key in ("r2", "rmse", "mae", "calibrated_equation", "n_obs"):
            if key in inner:
                summary[key] = inner[key]
        ranked = inner.get("ranked")
        if isinstance(ranked, list):
            summary["ranked"] = [
                {
                    "name": item.get("candidate_name"),
                    "r2": item.get("r2"),
                    "bic": item.get("bic"),
                    "equation": item.get("calibrated_equation"),
                }
                for item in ranked[:3]
            ]

    if result.get("kind") == "ode_simulation":
        summary["success"] = result.get("success")
        summary["n_points"] = (result.get("t") or {}).get("n_points")
        summary["final_state"] = result.get("final")

    if "stiffness_ratio" in result:
        summary["stiffness_ratio"] = result["stiffness_ratio"]
        summary["is_stiff"] = result.get("is_stiff")

    if "diagnostic_code" in result:
        summary["diagnostic_code"] = result["diagnostic_code"]

    if not summary.keys() - {"status", "tool"}:
        summary["result_keys"] = sorted(result)[:12]
    return summary


def interpretation_answer(record: dict[str, Any]) -> str:
    lines = ["Variables and roles:"]
    for variable in record["problem"]["variables"]:
        parts = [
            f"{variable['name']} ({variable.get('symbol', variable['name'])})",
            f"role={variable['role']}",
            f"unit={variable.get('unit', '1')}",
        ]
        if variable.get("description"):
            parts.append(variable["description"])
        lines.append("- " + "; ".join(parts))
    lines.append("")
    lines.append(
        "The task is to infer the governing relationship from the observations, "
        "leaving unknown parameters symbolic until calibration."
    )
    return "\n".join(lines)


def result_interpretation_answer(summary: dict[str, Any]) -> str:
    status = summary.get("status")
    tool = summary.get("tool")
    if "calibrated_equation" in summary:
        return (
            f"The calibration {status.lower()}. The fitted relationship is "
            f"`{summary['calibrated_equation']}` with R^2={summary.get('r2'):.6g} and "
            f"RMSE={summary.get('rmse'):.6g} over {summary.get('n_obs')} observations. "
            "The parameters are estimated, not assumed."
        )
    if summary.get("ranked"):
        best = summary["ranked"][0]
        return (
            f"Candidate ranking {status.lower()}. The best model is {best['name']} "
            f"(`{best.get('equation')}`) with BIC={best.get('bic'):.6g}. "
            "Simpler alternatives are retained only if their fit is comparable."
        )
    if summary.get("dimensionally_consistent") is not None:
        verdict = "consistent" if summary["dimensionally_consistent"] else "inconsistent"
        return (
            f"The dimensional analysis returned {status.lower()}. The equation is "
            f"dimensionally {verdict}: LHS [{summary.get('lhs_dimension')}], "
            f"RHS [{summary.get('rhs_dimension')}]."
        )
    if summary.get("kind") == "ode_simulation" or summary.get("final_state") is not None:
        return (
            f"The ODE simulation {status.lower()}. It produced {summary.get('n_points')} output "
            f"points; the final state is {json.dumps(summary.get('final_state'), sort_keys=True)}."
        )
    if "stiffness_ratio" in summary:
        return (
            f"The stiffness audit {status.lower()}. The stiffness ratio is "
            f"{summary['stiffness_ratio']:.6g}; the system is "
            f"{'stiff' if summary['is_stiff'] else 'non-stiff'}."
        )
    if "primary_equation" in summary:
        return (
            f"Formulation {status.lower()}. The leading candidate is "
            f"`{summary['primary_equation']}`, with {summary.get('n_candidates', 0)} alternatives."
        )
    return f"The tool call returned {status}. Key fields: {json.dumps(summary, sort_keys=True)}."


def reporting_answer(record: dict[str, Any], events: list[dict[str, Any]]) -> str:
    statuses = [event["status"] for event in events]
    lines = [
        "# Scientific report",
        "",
        f"**Problem.** {record['problem']['description']}",
        "",
        f"**Domain.** {record['metadata']['domain']}",
        f"**Observations.** `{record['problem']['observations_ref']}`",
        "",
        "## Analysis",
    ]
    calibration = next(
        (
            event["result"]["result"]
            for event in events
            if isinstance(event.get("result", {}).get("result"), dict)
            and "calibrated_equation" in event["result"]["result"]
        ),
        None,
    )
    if calibration:
        lines.append(
            f"The calibrated relationship is `{calibration['calibrated_equation']}` "
            f"with R^2={calibration['r2']:.6g} and RMSE={calibration['rmse']:.6g}."
        )
    simulation = next(
        (event["result"] for event in events if event.get("result", {}).get("kind") == "ode_simulation"),
        None,
    )
    if simulation:
        lines.append(
            f"The ODE simulation produced {simulation['t']['n_points']} points; "
            f"the final state is {json.dumps(simulation.get('final'), sort_keys=True)}."
        )
    lines.extend(["", "## Verification"])
    lines.append(f"Recorded {len(events)} Rosolver actions with statuses: {', '.join(statuses)}.")
    failed = [event for event in events if not event["ok"]]
    if failed:
        lines.append(f"{len(failed)} action(s) failed and are reported as failures, not successes.")
    else:
        lines.append("No tool action failed.")
    lines.extend(
        [
            "",
            "## Limits",
            "The conclusion is limited to the observed range and the stated assumptions. "
            "Parameters are estimates with the reported uncertainty, not exact constants.",
        ]
    )
    return "\n".join(lines)
