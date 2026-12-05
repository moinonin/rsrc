"""Reward engine: version, determinism, bounds, and recomputation."""

from __future__ import annotations

from rsrc.training.reward import REWARD_VERSION, compute_reward


def _event(status: str = "Passed", result: dict | None = None, error: str | None = None) -> dict:
    return {"status": status, "ok": status == "Passed", "result": result or {}, "error": error}


def test_reward_version_is_pinned() -> None:
    assert REWARD_VERSION == "reward-1.0.0"


def test_reward_is_deterministic() -> None:
    event = _event(result={"result": {"r2": 0.97}})
    first = compute_reward(event, 2, 8, 0)
    second = compute_reward(event, 2, 8, 0)
    assert first == second
    assert abs(first - 0.35 * 0.97 - 0.25 - 0.15 - 0.10 * (1 - 3 / 10)) < 1e-9


def test_reward_recomputes_from_stored_outcomes() -> None:
    """The reward depends only on the stored event payload, never on context."""
    event = _event("Warning", {"result": {"ranked": [{"r2": 0.8}]}})
    recomputed = compute_reward(event, 1, 5, 1)
    assert recomputed == compute_reward(dict(event), 1, 5, 1)
    assert -0.15 <= recomputed <= 1.0


def test_failed_action_is_penalised() -> None:
    ok_reward = compute_reward(_event(), 0, 6, 0)
    failed_reward = compute_reward(_event("Failed"), 0, 6, 2)
    assert failed_reward < ok_reward
    assert failed_reward >= -0.15


def test_dimensionally_inconsistent_result_zeroes_physical_term() -> None:
    consistent = compute_reward(_event(result={"equation_check": {"consistent": True}}), 0, 4, 0)
    inconsistent = compute_reward(_event(result={"equation_check": {"consistent": False}}), 0, 4, 0)
    assert inconsistent < consistent
