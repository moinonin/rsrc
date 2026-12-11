"""Tests for the System One enforcement path in the multi-step agent loop.

These cover the wiring that the live run exercised but that no unit test
covered: System One owning the action selection, the deterministic
reparameterisation reaching the executed call, and the per-item counters
that make the intervention auditable.

The backend is a stub, so the tests are fast and deterministic: they assert
the *protocol* (who chose the action, what arguments were executed, what was
counted), not the model's language quality.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import benchmark_rsrc  # noqa: E402

from rsrc.training.system_one import SystemOneDecision, SystemOnePolicy  # noqa: E402


class _StubBackend:
    """A backend that replays a scripted list of generations.

    Each generation is a JSON tool call. The backend records every prompt it
    was given so a test can assert that the System One directive reached the
    model.
    """

    def __init__(self, generations: list[str]) -> None:
        self.generations = list(generations)
        self.prompts: list[str] = []
        self.calls = 0

    def generate(self, prompt: str, max_new_tokens: int, temperature: float, seed: int) -> tuple[str, int]:
        self.prompts.append(prompt)
        if self.calls >= len(self.generations):
            # Exhausted: repeat the last one so the loop terminates.
            text = self.generations[-1] if self.generations else "{}"
        else:
            text = self.generations[self.calls]
        self.calls += 1
        return text, 10


class _StubTokenizer:
    """A tokenizer that renders a chat template without needing a model."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        rendered = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
        return rendered + ("\nassistant:" if add_generation_prompt else "")


class _StubHarness:
    """A harness that records the executed calls and returns a fixed status."""

    def __init__(self, *, calibration_status: str = "Warning") -> None:
        self.calibration_status = calibration_status
        self.executed: list[tuple[str, dict[str, Any]]] = []

    def execute(self, action: str, arguments: dict[str, Any]):
        self.executed.append((action, dict(arguments)))
        status = self.calibration_status if action == "calibration" else "Passed"
        ok = status != "Failed"
        return status, ok, None, f"rosolver_{action}", {"status": status}

    def repair_equation(self, arguments: dict[str, Any]) -> dict[str, Any]:
        return arguments

    def resolve_data_arguments(self, arguments: dict[str, Any]) -> dict[str, Any]:
        return arguments


def _call(action: str, arguments: dict[str, Any] | None = None) -> str:
    return json.dumps({"action": action, "arguments": arguments or {}})


def _arrhenius_arguments() -> dict[str, Any]:
    return {
        "equation": "k = A*exp(-Ea/(R*T))",
        "free_params": ["A", "Ea", "R"],
        "bounds": {"A": [100.0, 10000.0], "Ea": [1000.0, 10000.0], "R": [8.0, 8.5]},
        "target": "k",
        "mode": "single",
        "data": {"$ref": "public/observations/rsrc-exp-b174f9e7718a.parquet"},
    }


def _item() -> dict[str, Any]:
    """A minimal curated item, shaped like the real ones."""
    problem = {
        "variables": [
            {"name": "T", "symbol": "T", "role": "independent", "unit": "K"},
            {"name": "k", "symbol": "k", "role": "dependent", "unit": "1/s"},
        ],
        "constraints": [],
    }
    user = (
        "Select the next computational action.\n\n"
        + json.dumps(problem)
        + "\n\nActions already taken:\n[]"
    )
    return {
        "sample_id": "rsrc-sft-test0001",
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": _call("dimensional_analysis")},
        ],
        "provenance": {"seed_id": "arrhenius_001", "experiment_id": "rsrc-exp-b174f9e7718a"},
    }


def _args(**overrides: Any) -> SimpleNamespace:
    base = SimpleNamespace(
        backend="local",
        kv_cache=False,
        model="stub-model",
        adapter=None,
        max_steps=6,
        prompt_format="chat",
        temperature=0.0,
        seed=1,
        max_new_tokens=256,
        data_root=str(REPO_ROOT / "data"),
        system_one_guide=True,
        system_one_enforce=True,
        _system_one_policy=None,
    )
    for key, value in overrides.items():
        setattr(base, key, value)
    return base


def _synthetic_corpus() -> list[dict[str, Any]]:
    """A tiny corpus with the same shape as the offline policy transitions."""
    rows: list[dict[str, Any]] = []
    for _ in range(3):
        history: list[dict[str, Any]] = []
        for action in (
            "dimensional_analysis",
            "formulation",
            "calibration",
            "rank_candidates",
            "scale_audit",
            "report",
        ):
            rows.append(
                {
                    "state": {
                        "problem": {
                            "domain": "chemistry",
                            "variables": [
                                {"name": "T", "symbol": "T", "role": "independent", "unit": "K"},
                                {"name": "k", "symbol": "k", "role": "dependent", "unit": "1/s"},
                            ],
                        },
                        "available_actions": [
                            "dimensional_analysis",
                            "formulation",
                            "calibration",
                            "rank_candidates",
                            "scale_audit",
                            "report",
                        ],
                        "history": list(history),
                    },
                    "action": {"action": action},
                    "reward": 0.6,
                    "terminal": action == "report",
                }
            )
            history.append({"action": action, "status": "Passed", "ok": True})
    return rows


class _AlwaysRemediatingPolicy(SystemOnePolicy):
    """A policy that reports a calibration remediation whenever a Warning is
    in the history, and otherwise picks the first label.

    Subclassing keeps the real ``decide`` machinery (confidence, entropy,
    escalation directive, prompt hint) under test.
    """

    def decide(self, state: dict[str, Any], *, sft_executable_actions: set[str] | None = None):
        history = state.get("history") or []
        warned = any(
            str(entry.get("status")) == "Warning"
            and str(entry.get("action")) == "calibration"
            for entry in history
        )
        if warned:
            from rsrc.training.system_one import SystemOneDecision

            return SystemOneDecision(
                action="calibration",
                confidence=0.9,
                entropy=0.1,
                probabilities={"calibration": 0.9},
                should_stop=False,
                escalate_to_system_two=True,
                directive="escalate_non_identifiable_calibration",
                prompt_hint="Re-calibrate with a repaired parameterisation.",
                remediation="calibration",
            )
        return super().decide(state, sft_executable_actions=sft_executable_actions)


def _always_remediating() -> _AlwaysRemediatingPolicy:
    policy = _AlwaysRemediatingPolicy.train(_synthetic_corpus())
    return policy


def test_system_one_overrides_the_models_action_choice() -> None:
    """When System One selects an action, that action is the one executed --
    even if the model proposed something else."""
    item = _item()
    backend = _StubBackend(
        [
            _call("dimensional_analysis"),  # step 0
            _call("simulation"),  # step 1: System One wants formulation
            _call("simulation"),  # the re-prompted attempt
        ]
    )
    harness = _StubHarness()
    policy = _always_remediating()

    # Force System One to select "formulation" at every step.
    original_decide = policy.decide

    def decide(state, *, sft_executable_actions=None):
        decision = original_decide(state, sft_executable_actions=sft_executable_actions)
        if decision.action == "calibration" and decision.remediation == "calibration":
            return decision
        return SystemOneDecision(
            action="formulation",
            confidence=decision.confidence,
            entropy=decision.entropy,
            probabilities=decision.probabilities,
            should_stop=False,
            escalate_to_system_two=decision.escalate_to_system_two,
            directive=decision.directive,
            prompt_hint=decision.prompt_hint,
            remediation=decision.remediation,
        )

    policy.decide = decide  # type: ignore[method-assign]

    result = benchmark_rsrc._run_agent_item(
        item=item,
        item_id=item["sample_id"],
        sample_idx=0,
        backend=backend,
        harness=harness,
        tokenizer=_StubTokenizer(),
        args=_args(_system_one_policy=policy),
    )

    executed = [action for action, _ in harness.executed]
    assert executed, "nothing was executed"
    assert "simulation" not in executed, (
        "the model's proposed action must not be executed when System One "
        f"selects a different one; executed: {executed}"
    )
    assert result["action_overrides"] >= 1
    assert result["system_one_enforced"] is True


def test_the_system_one_directive_reaches_the_model_on_a_conflict() -> None:
    """The model is re-prompted once with the policy's directive, so it can
    supply the right arguments for the action System One chose."""
    item = _item()
    backend = _StubBackend([_call("dimensional_analysis"), _call("simulation")])
    harness = _StubHarness()

    policy = _always_remediating()
    original_decide = policy.decide

    def decide(state, *, sft_executable_actions=None):
        decision = original_decide(state, sft_executable_actions=sft_executable_actions)
        if decision.action == "calibration" and decision.remediation == "calibration":
            return decision
        return SystemOneDecision(
            action="formulation",
            confidence=decision.confidence,
            entropy=decision.entropy,
            probabilities=decision.probabilities,
            should_stop=False,
            escalate_to_system_two=decision.escalate_to_system_two,
            directive=decision.directive,
            prompt_hint=decision.prompt_hint,
            remediation=decision.remediation,
        )

    policy.decide = decide  # type: ignore[method-assign]

    benchmark_rsrc._run_agent_item(
        item=item,
        item_id=item["sample_id"],
        sample_idx=0,
        backend=backend,
        harness=harness,
        tokenizer=_StubTokenizer(),
        args=_args(_system_one_policy=policy),
    )

    assert len(backend.prompts) >= 2
    assert any("System One policy directive" in prompt for prompt in backend.prompts), (
        "the enforcement directive must reach the model's prompt"
    )


def test_the_repair_is_applied_to_the_executed_calibration() -> None:
    """The deterministic reparameterisation overrides the model's arguments.

    The governing LLM was never trained on the identifiable form, so its
    re-calibration would repeat the same broken call; the policy's repair is
    what reaches the tool.
    """
    item = _item()
    backend = _StubBackend(
        [
            _call("dimensional_analysis"),
            _call("calibration", _arrhenius_arguments()),
            _call("calibration", _arrhenius_arguments()),
        ]
    )
    harness = _StubHarness(calibration_status="Warning")

    policy = _always_remediating()
    original_decide = policy.decide

    def decide(state, *, sft_executable_actions=None):
        decision = original_decide(state, sft_executable_actions=sft_executable_actions)
        if decision.action == "calibration" and decision.remediation == "calibration":
            return decision
        return SystemOneDecision(
            action="calibration",
            confidence=decision.confidence,
            entropy=decision.entropy,
            probabilities=decision.probabilities,
            should_stop=False,
            escalate_to_system_two=decision.escalate_to_system_two,
            directive=decision.directive,
            prompt_hint=decision.prompt_hint,
            remediation=decision.remediation,
        )

    policy.decide = decide  # type: ignore[method-assign]

    result = benchmark_rsrc._run_agent_item(
        item=item,
        item_id=item["sample_id"],
        sample_idx=0,
        backend=backend,
        harness=harness,
        tokenizer=_StubTokenizer(),
        args=_args(_system_one_policy=policy),
    )

    calibrations = [args for action, args in harness.executed if action == "calibration"]
    assert calibrations, "no calibration was executed"

    repaired = calibrations[-1]
    assert "k_ref" in repaired["equation"], (
        f"the executed calibration was not reparameterised: {repaired['equation']}"
    )
    assert repaired["free_params"] == ["k_ref", "B"]
    assert "A" not in repaired["free_params"]
    assert result["repairs_applied"] >= 1


def test_a_calibration_repair_never_leaves_a_ranking_shaped_call() -> None:
    """A repaired calibration must be a *fit*.

    Rosolver's `calibration` tool has two modes. A call that carries the
    ranking keys but is executed as a plain fit returns no metrics at all and
    surfaces as "calibration produced no r2 metric" -- a mis-shaped call
    indistinguishable from a bad fit.
    """
    from rsrc.training.system_one import centre_arrhenius_arguments

    ranking_shaped = {
        **_arrhenius_arguments(),
        "mode": "rank_candidates",
        "relations": ["k = f(T)"],
        "wrt": "T",
        "criterion": "bic",
    }
    repaired = centre_arrhenius_arguments(ranking_shaped, t_ref=444.7771)
    assert repaired["mode"] == "single"
    for key in ("relations", "wrt", "criterion"):
        assert key not in repaired


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
