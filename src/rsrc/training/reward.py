"""Versioned deterministic reward for System One policy transitions."""

from __future__ import annotations

from typing import Any

REWARD_VERSION = "reward-1.0.0"

PASS_STATUSES = {"Passed"}
SOFT_STATUSES = {"Warning", "Inconclusive", "NotAssessed", "SchemeDependent"}


def compute_reward(
    event: dict[str, Any],
    step: int,
    budget: int,
    failed_so_far: int,
) -> float:
    """Compute a deterministic reward from stored, public outcomes."""
    status = str(event.get("status", "Failed"))
    validation = 1.0 if status in PASS_STATUSES else 0.5 if status in SOFT_STATUSES else 0.0

    result = event.get("result") or {}
    discovery = validation
    inner = result.get("result")
    if isinstance(inner, dict):
        r2 = inner.get("r2")
        if r2 is not None:
            discovery = max(0.0, min(1.0, float(r2)))
        ranked = inner.get("ranked")
        if isinstance(ranked, list) and ranked and ranked[0].get("r2") is not None:
            discovery = max(0.0, min(1.0, float(ranked[0]["r2"])))
    if isinstance(result.get("equation_check"), dict):
        discovery = 1.0 if result["equation_check"].get("consistent") else 0.0
    if result.get("kind") == "ode_simulation":
        discovery = 1.0 if result.get("success") else 0.0
    if "stiffness_ratio" in result:
        discovery = 0.0 if result.get("has_growing_mode") else validation

    physical = 1.0
    if isinstance(result.get("equation_check"), dict):
        physical = 1.0 if result["equation_check"].get("consistent") else 0.0
    if result.get("dimensionally_homogeneous") is False:
        physical = 0.0

    efficiency = validation * max(0.0, 1.0 - (step + 1) / (budget + 2))
    failure_cost = min(0.3, 0.1 * failed_so_far)
    invalid_cost = 0.05 if "Validation" in str(event.get("error") or "") else 0.0

    reward = (
        0.35 * discovery
        + 0.25 * validation
        + 0.15 * physical
        + 0.10 * efficiency
        - 0.10 * failure_cost
        - invalid_cost
    )
    return round(max(-0.15, min(1.0, reward)), 12)
