"""Build RSRC-POLICY transitions from recorded Rosolver trajectories."""

from __future__ import annotations

import copy
from typing import Any

from rsrc.adapters.rosolver import RosolverAdapter
from rsrc.schemas.models import PolicyTransition
from rsrc.training.prompts import redact_arguments, summarize_result
from rsrc.training.reward import REWARD_VERSION, compute_reward


def build_policy(record: dict[str, Any], events: list[dict[str, Any]]) -> list[PolicyTransition]:
    observations_ref = record["problem"]["observations_ref"]
    action_mask = RosolverAdapter().supported_actions()
    budget = len(events)
    base_state = _base_state(record, budget, action_mask)
    state = copy.deepcopy(base_state)
    transitions: list[PolicyTransition] = []
    failed_so_far = 0

    for index, event in enumerate(events):
        if not event.get("ok", False):
            failed_so_far += 1
        action = {
            "action": event["label"],
            "tool": event["tool"],
            "arguments": redact_arguments(event.get("arguments", {}), observations_ref),
        }
        outcome_summary = summarize_result(event, observations_ref)
        reward = compute_reward(event, index, budget, failed_so_far)
        terminal = index == len(events) - 1

        next_state = copy.deepcopy(state)
        next_state["step"] = index + 1
        next_state["history"].append(
            {"action": event["label"], "status": event["status"], "ok": event["ok"]}
        )
        if "r2" in outcome_summary:
            next_state["best_r2"] = max(next_state.get("best_r2") or 0.0, outcome_summary["r2"])
        next_state["failed_actions"] = failed_so_far
        next_state["terminal"] = terminal

        transitions.append(
            PolicyTransition(
                transition_id=f"{record['experiment_id']}-policy-{index:02d}",
                state=state,
                action=action,
                next_state=next_state,
                outcome={
                    "status": event["status"],
                    "ok": event["ok"],
                    "error": event.get("error"),
                    "summary": outcome_summary,
                },
                reward=reward,
                terminal=terminal,
                reward_version=REWARD_VERSION,
            )
        )
        state = next_state
    return transitions


def _base_state(
    record: dict[str, Any],
    budget: int,
    action_mask: list[str],
) -> dict[str, Any]:
    problem = record["problem"]
    return {
        "problem": {
            "domain": record["metadata"]["domain"],
            "description": problem["description"],
            "variables": problem["variables"],
            "assumptions": problem.get("known_assumptions", []),
            "constraints": problem.get("constraints", []),
            "observations_ref": problem["observations_ref"],
        },
        "budget": budget,
        "step": 0,
        "history": [],
        "best_r2": None,
        "failed_actions": 0,
        "available_actions": action_mask,
        "terminal": False,
    }
