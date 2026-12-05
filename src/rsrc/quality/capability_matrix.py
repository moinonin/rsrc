"""Capability matrix: which Rosolver actions each seed domain exercises.

The matrix is derived from the registered seeds' action plans and expected
tools; it documents adapter coverage (tool x domain) and the actions the
catalog never exercises.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rsrc.adapters.rosolver import RosolverAdapter
from rsrc.registry.loader import SeedRegistry
from rsrc.training.baselines import normalize_action

# Planner coverage by system type: the planner emits these actions on top of
# whatever the seed metadata declares (kept in step with execution/planner.py).
# screen_candidates is deliberately unplanned: its gatekeeper calibrates
# candidates against data columns, which requires numeric-constant candidate
# forms; RSRC explicit families keep parameters symbolic and use
# rank_candidates for model discrimination instead.
_PLANNER_ACTIONS = {
    "explicit": [],
    "ode": ["validate_model"],
    "pde": [],
}


def build_capability_matrix(seeds_root: Path | str = "data/seeds") -> dict[str, Any]:
    registry = SeedRegistry(seeds_root)
    seeds = registry.load_all()
    supported = RosolverAdapter().supported_actions()

    by_domain: dict[str, set[str]] = {}
    by_seed: dict[str, list[str]] = {}
    for seed in seeds:
        planned = [*seed.rosolver.action_plan, *seed.rosolver.expected_tools]
        planned += _PLANNER_ACTIONS.get(seed.system.type, [])
        actions = sorted(
            {
                normalize_action(action)
                for action in planned
                if normalize_action(action) in supported
            }
        )
        by_seed[seed.seed_id] = actions
        by_domain.setdefault(seed.domain, set()).update(actions)

    exercised = sorted(set().union(*by_domain.values())) if by_domain else []
    unexercised = [action for action in supported if action not in exercised]
    return {
        "adapter_version": RosolverAdapter().supported_actions(),
        "domains": {
            domain: sorted(actions) for domain, actions in sorted(by_domain.items())
        },
        "seeds": {seed_id: actions for seed_id, actions in sorted(by_seed.items())},
        "unexercised_adapter_actions": unexercised,
        "coverage": {
            "adapter_actions": len(supported),
            "exercised_actions": len(exercised),
            "domains": len(by_domain),
            "seeds": len(by_seed),
        },
    }


def _capability_matrix_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# RSRC capability matrix",
        "",
        "Adapter actions exercised by the registered seed catalog, per domain.",
        "",
        "| Domain | Adapter actions |",
        "| --- | --- |",
    ]
    for domain, actions in payload["domains"].items():
        lines.append(f"| {domain} | {', '.join(actions)} |")
    lines.extend(
        [
            "",
            f"Adapter actions never exercised by the catalog: "
            f"{', '.join(payload['unexercised_adapter_actions']) or 'none'}.",
            "",
        ]
    )
    return "\n".join(lines)
