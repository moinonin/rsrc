"""Unit, leakage-invariance, and escalation-gate tests for SystemOnePolicy."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from rsrc.training.evaluate_policy import main as eval_policy_main
from rsrc.training.system_one import (
    SystemOnePolicy,
    centre_arrhenius_arguments,
    evaluate_system_one,
    extract_public_features,
    remediation_action,
    repair_calibration_arguments,
    state_from_agent_item,
)


def _var(name: str, role: str, unit: str = "1") -> dict[str, Any]:
    return {"name": name, "symbol": name, "role": role, "unit": unit}


def _make_trajectory(
    exp_id: str,
    domain: str,
    variables: list[dict[str, Any]],
    actions: list[str],
    *,
    budget: int | None = None,
) -> list[dict[str, Any]]:
    eff_budget = budget if budget is not None else len(actions)
    history: list[dict[str, Any]] = []
    out: list[dict[str, Any]] = []
    avail = [
        "calibration",
        "dimensional_analysis",
        "formulation",
        "rank_candidates",
        "report",
        "scale_audit",
        "simulation",
        "validate_model",
        "validate_results",
        "verification",
    ]
    for idx, act in enumerate(actions):
        state = {
            "problem": {
                "domain": domain,
                "description": f"Synthetic test problem {exp_id}",
                "variables": variables,
                "assumptions": ["idealized"],
                "constraints": ["x >= 0"],
                "observations_ref": f"public/observations/{exp_id}.parquet",
            },
            "budget": eff_budget,
            "step": idx,
            "history": list(history),
            "best_r2": 0.995 if "calibration" in [h["action"] for h in history] else None,
            "failed_actions": 0,
            "available_actions": avail,
            "terminal": False,
        }
        next_hist = [*history, {"action": act, "status": "Passed", "ok": True}]
        is_term = idx == len(actions) - 1
        next_state = {
            **state,
            "step": idx + 1,
            "history": next_hist,
            "best_r2": 0.995
            if act == "calibration" or state["best_r2"] is not None
            else None,
            "terminal": is_term,
        }
        out.append(
            {
                "transition_id": f"{exp_id}-policy-{idx:02d}",
                "state": state,
                "action": {"action": act, "tool": f"rosolver_{act}", "arguments": {}},
                "next_state": next_state,
                "outcome": {"status": "Passed", "ok": True, "error": None, "summary": {}},
                "reward": 0.85,
                "terminal": is_term,
                "reward_version": "reward-1.0.0",
            }
        )
        history = next_hist
    return out


def _synthetic_corpus() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for k in range(6):
        # Explicit law
        rows.extend(
            _make_trajectory(
                f"exp-explicit-{k}",
                "mechanics",
                [_var("t", "independent", "s"), _var("a", "parameter", "m/s^2")],
                [
                    "dimensional_analysis",
                    "formulation",
                    "calibration",
                    "rank_candidates",
                    "scale_audit",
                    "report",
                ],
            )
        )
        # 1-state ODE
        rows.extend(
            _make_trajectory(
                f"exp-ode1-{k}",
                "chemistry",
                [_var("t", "independent", "s"), _var("k", "parameter", "1/s"), _var("c", "state", "mol/m^3")],
                ["dimensional_analysis", "validate_model", "simulation", "verification", "report"],
            )
        )
        # 2-state ODE
        rows.extend(
            _make_trajectory(
                f"exp-ode2-{k}",
                "dynamical_systems",
                [
                    _var("t", "independent", "s"),
                    _var("a", "parameter", "1/s"),
                    _var("x", "state", "1"),
                    _var("y", "state", "1"),
                ],
                [
                    "dimensional_analysis",
                    "dimensional_analysis",
                    "validate_model",
                    "simulation",
                    "verification",
                    "report",
                ],
            )
        )
    return rows


def test_budget_and_terminal_flag_invariance() -> None:
    transitions = _synthetic_corpus()
    policy = SystemOnePolicy.train(transitions, epochs=250, seed=7)

    sample_state = transitions[2]["state"]
    f_base = extract_public_features(sample_state, policy.domains)
    mutated = {**sample_state, "budget": 9999, "terminal": True}
    f_mut = extract_public_features(mutated, policy.domains)

    assert np.array_equal(f_base, f_mut)
    assert np.allclose(policy.predict_proba(sample_state), policy.predict_proba(mutated))
    assert policy.predict_action(sample_state) == policy.predict_action(mutated)


def test_disambiguates_explicit_ode1_ode2_and_terminal_stop(tmp_path: Path) -> None:
    transitions = _synthetic_corpus()
    policy = SystemOnePolicy.train(transitions, epochs=300, seed=11)

    saved = policy.save(tmp_path / "sys1")
    reloaded = SystemOnePolicy.load(saved.parent)

    metrics = evaluate_system_one(reloaded, transitions)
    assert metrics["action_accuracy"]["system_one"] == 1.0
    assert metrics["terminal_stop_accuracy"] == 1.0
    assert metrics["budget_invariance_rate"] == 1.0
    assert metrics["invalid_action_rate"] == 0.0

    # SFT mode folds 'report' -> 'stop' when 'report' is absent from SFT vocabulary
    terminal_tr = [t for t in transitions if t["action"]["action"] == "report"][0]
    sft_dec = reloaded.decide(
        terminal_tr["state"],
        sft_executable_actions={
            "dimensional_analysis",
            "formulation",
            "calibration",
            "rank_candidates",
            "scale_audit",
            "simulation",
            "verification",
        },
    )
    assert sft_dec.should_stop is True
    assert sft_dec.action == "stop"


def test_action_mask_and_escalation_gates() -> None:
    transitions = _synthetic_corpus()
    policy = SystemOnePolicy.train(transitions, epochs=200, seed=3)

    # 1. Action mask restricts output to legal actions
    restricted_state = {
        **transitions[0]["state"],
        "available_actions": ["scale_audit"],
    }
    dec_masked = policy.decide(restricted_state)
    assert dec_masked.action in {"scale_audit", "stop"}

    # 2. Unresolved calibration Warning triggers non-identifiability escalation
    warn_state = {
        **transitions[0]["state"],
        "history": [
            {"action": "dimensional_analysis", "status": "Passed", "ok": True},
            {"action": "formulation", "status": "Passed", "ok": True},
            {"action": "calibration", "status": "Warning", "ok": True},
        ],
    }
    dec_warn = policy.decide(warn_state)
    assert dec_warn.escalate_to_system_two is True
    assert dec_warn.directive == "escalate_non_identifiable_calibration"
    assert dec_warn.prompt_hint is not None and "fixed_params" in dec_warn.prompt_hint

    # 3. Failed tool call triggers tool-failure escalation
    fail_state = {
        **transitions[0]["state"],
        "history": [
            {"action": "dimensional_analysis", "status": "Failed", "ok": False},
        ],
    }
    dec_fail = policy.decide(fail_state)
    assert dec_fail.escalate_to_system_two is True
    assert dec_fail.directive == "escalate_tool_failure"


# ---------------------------------------------------------------------------
# Remediation layer
#
# The escalation gate detects an unresolved calibration Warning, but the
# offline corpus contains no repair trajectory: every post-Warning label is a
# downstream action (report / rank_candidates / scale_audit) that cannot fix
# an upstream identifiability failure. The remediation layer supplies the
# re-planning move the data cannot teach.
# ---------------------------------------------------------------------------


def _warn_history() -> list[dict[str, Any]]:
    return [
        {"action": "dimensional_analysis", "status": "Passed", "ok": True},
        {"action": "formulation", "status": "Passed", "ok": True},
        {"action": "calibration", "status": "Warning", "ok": True},
    ]


def test_remediation_recalibrates_after_warning() -> None:
    state = {"history": _warn_history()}
    assert remediation_action(state) == "calibration"


def test_remediation_is_none_without_history() -> None:
    assert remediation_action({"history": []}) is None


def test_remediation_respects_the_retry_budget() -> None:
    """A second warning must not send the policy into an infinite retry."""
    history = _warn_history()
    history.append({"action": "calibration", "status": "Warning", "ok": True})
    state = {"history": history}
    assert remediation_action(state, max_calibration_retries=2) is None
    assert remediation_action(state, max_calibration_retries=3) == "calibration"


def test_remediation_respects_the_executable_action_set() -> None:
    """A governing model that cannot calibrate must not be told to."""
    state = {"history": _warn_history()}
    assert (
        remediation_action(state, sft_executable_actions={"rank_candidates", "report"})
        == "rank_candidates"
    )


def test_remediation_returns_the_failing_action_after_a_tool_failure() -> None:
    state = {
        "history": [
            {"action": "dimensional_analysis", "status": "Failed", "ok": False},
        ]
    }
    assert remediation_action(state) == "dimensional_analysis"


def test_remediation_ignores_a_resolved_warning() -> None:
    """A later successful calibration clears the warning."""
    history = _warn_history()
    history.append({"action": "calibration", "status": "Passed", "ok": True})
    assert remediation_action({"history": history}) is None


def test_policy_decides_to_recalibrate_after_a_warning() -> None:
    transitions = _synthetic_corpus()
    policy = SystemOnePolicy.train(transitions)
    state = {
        **transitions[0]["state"],
        "history": _warn_history(),
    }
    dec = policy.decide(state)
    assert dec.action == "calibration"
    assert dec.remediation == "calibration"
    assert dec.escalate_to_system_two is True
    assert dec.directive == "escalate_non_identifiable_calibration"
    assert dec.should_stop is False


def test_policy_reports_no_remediation_on_a_clean_trajectory() -> None:
    transitions = _synthetic_corpus()
    policy = SystemOnePolicy.train(transitions)
    dec = policy.decide(transitions[0]["state"])
    assert dec.remediation is None


# ---------------------------------------------------------------------------
# Deterministic Arrhenius reparameterisation
# ---------------------------------------------------------------------------


def test_arrhenius_repair_produces_the_identifiable_form() -> None:
    arguments = {
        "equation": "k = A*exp(-Ea/(R*T))",
        "free_params": ["A", "Ea", "R"],
        "bounds": {"A": [100.0, 10000.0], "Ea": [1000.0, 10000.0], "R": [8.0, 8.5]},
        "target": "k",
    }
    repaired = repair_calibration_arguments(arguments, t_ref=444.7771)
    assert repaired is not None
    assert repaired["equation"] == "k = k_ref*exp(-B*(1/T - 1/444.7771))"
    assert repaired["free_params"] == ["k_ref", "B"]
    assert repaired["bounds"] == {"k_ref": [100.0, 10000.0], "B": [1.0, 5000.0]}
    # The rest of the call is preserved.
    assert repaired["target"] == "k"


def test_arrhenius_repair_leaves_other_equations_alone() -> None:
    """A deterministic rewrite of an equation the policy does not understand
    would be a guess dressed up as a policy."""
    arguments = {"equation": "y = a*x + b", "free_params": ["a", "b"]}
    assert repair_calibration_arguments(arguments, t_ref=400.0) is None


def test_arrhenius_repair_requires_a_reference_temperature() -> None:
    arguments = {"equation": "k = A*exp(-Ea/(R*T))", "free_params": ["A", "Ea", "R"]}
    assert repair_calibration_arguments(arguments, t_ref=None) is None
    assert repair_calibration_arguments(arguments, t_ref=0.0) is None


def test_centre_arrhenius_arguments_inlines_the_reference_temperature() -> None:
    """Rosolver resolves every free symbol in a fitted equation against the
    observation columns, so T_ref cannot stay symbolic."""
    repaired = centre_arrhenius_arguments({"equation": "k = A*exp(-Ea/(R*T))"}, t_ref=450.0)
    assert "1/450.0000" in repaired["equation"]
    assert "T_ref" not in repaired["equation"]
    assert repaired["reference_temperature"]["value"] == 450.0


def test_agent_item_bridge_and_cli_entry_point(tmp_path: Path) -> None:
    transitions = _synthetic_corpus()
    train_p = tmp_path / "train.jsonl"
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    eval_p = eval_dir / "policy.jsonl"

    lines = "\n".join(json.dumps(t) for t in transitions) + "\n"
    train_p.write_text(lines)
    eval_p.write_text(lines)

    model_dir = tmp_path / "model_out"
    rc = eval_policy_main(
        [
            "--arch",
            "system_one",
            "--model",
            str(model_dir),
            "--dataset",
            str(eval_dir),
            "--train",
            str(train_p),
        ]
    )
    assert rc == 0
    assert (model_dir / "system_one.json").exists()
    assert (model_dir / "system_one_metrics.json").exists()
    assert (model_dir / "MODEL_CARD.md").exists()

    sft_item = {
        "provenance": {"domain": "mechanics", "seed_id": "kinematics_001"},
        "messages": [
            {"role": "system", "content": "You are a scientific assistant."},
            {
                "role": "user",
                "content": 'Problem:\n{"domain": "mechanics", "variables": [{"name": "t", "role": "independent"}], "constraints": []}\n\nActions already taken:\n[]',
            },
        ],
    }
    st = state_from_agent_item(
        sft_item, [{"action": "dimensional_analysis", "status": "Passed", "ok": True}]
    )
    assert st["problem"]["domain"] == "mechanics"
    assert len(st["history"]) == 1
