"""Separate model error from threshold artifact in the identifiability verdict.

Rosolver's identifiability check flags any parameter pair with
``|r| >= corr_threshold`` (default 0.98). On the Arrhenius section of
the test split, the large untrained model's *correct* call -- ``R``
fixed at 8.314 -- leaves a residual correlation of 0.9719-0.9868. Three
of the four Arrhenius experiments therefore return ``Warning`` while
converging with r2 above 0.985.

That is a threshold artifact, not a model error, and the two must not be
confused when arms are compared. This script measures, for one fixed
scientific parameterisation:

- the correlation the fit actually achieves (a property of the data and
  the model, independent of the threshold);
- the verdict Rosolver returns at each threshold.

It re-executes the fit once per experiment with the threshold raised
only for the *verdict*, never for the fit itself, so the reported
numbers are the model's, not the threshold's.

Usage:
    .venv/bin/python scripts/identifiability_sensitivity.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _extra in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import rsrc_agent_harness as h  # noqa: E402

SPLIT = REPO_ROOT / "data/curated/sft.test.jsonl"

THRESHOLDS = (0.98, 0.985, 0.99)

# The parameterisation the large untrained model produced on its own.
ARRHENIUS_FIXED_R: dict[str, Any] = {
    "mode": "single",
    "equation": "k = A * exp(-Ea / (R * T))",
    "free_params": ["A", "Ea"],
    "fixed_params": {"R": 8.314},
    "loss": "soft_l1",
    "missing_policy": "drop",
    "bounds": {"A": [100.0, 10000.0], "Ea": [1000.0, 10000.0]},
}

# The parameterisation the corpus as posed invites: every parameter free.
ARRHENIUS_ALL_FREE: dict[str, Any] = {
    "mode": "single",
    "equation": "k = A * exp(-Ea / (R * T))",
    "free_params": ["A", "Ea", "R"],
    "loss": "soft_l1",
    "missing_policy": "drop",
    "bounds": {"A": [100.0, 10000.0], "Ea": [1000.0, 10000.0], "R": [8.0, 8.5]},
}


def _observations_by_experiment() -> dict[str, str]:
    """``experiment_id`` -> ``observations_ref``, from the curated split."""
    from eval_adapter_section1 import load_split

    items = load_split(SPLIT, ["tool_selection"], 52)
    out: dict[str, str] = {}
    for item in items:
        user = next(
            (m["content"] for m in item["messages"] if m["role"] == "user"), ""
        )
        start = user.find("{")
        if start == -1:
            continue
        payload, _ = json.JSONDecoder().raw_decode(user[start:])
        experiment = str((item.get("provenance") or {}).get("experiment_id") or "")
        reference = str(payload.get("observations_ref") or "")
        if experiment and reference:
            out.setdefault(experiment, reference)
    return out


def _verdict_at(result: dict[str, Any], threshold: float) -> str:
    """The verdict Rosolver would return at ``threshold``.

    The fit itself is unchanged -- only the comparison the tier applies
    is relaxed, so the correlation, the r2 and the recovery are the
    model's own numbers.
    """
    ident = result.get("identifiability") or {}
    if not isinstance(ident, dict) or not ident:
        inner = result.get("result")
        ident = inner.get("identifiability") if isinstance(inner, dict) else {}
    if not isinstance(ident, dict) or not ident:
        return "unknown"
    if ident.get("numerical_rank") is not None and int(
        ident.get("numerical_rank") or 0
    ) < int(ident.get("n_params") or 0):
        # Rank deficiency is structural: no threshold makes it identifiable.
        return "rank_deficient"
    worst = ident.get("max_abs_correlation")
    if worst is None:
        return "unknown"
    return "identifiable" if float(worst) < threshold else "collinear"


def _run(harness: h.AgentHarness, base: dict[str, Any], reference: str) -> dict[str, Any]:
    arguments = dict(base)
    arguments.pop("action", None)
    arguments["data_path"] = reference
    status, ok, error, _tool, result = harness.execute("calibration", arguments)
    payload = result if isinstance(result, dict) else {}
    ident = payload.get("identifiability") or {}
    if not isinstance(ident, dict) or not ident:
        inner = payload.get("result")
        ident = inner.get("identifiability") if isinstance(inner, dict) else {}
    metrics = payload.get("metadata", {}).get("metrics", {}) if isinstance(
        payload.get("metadata"), dict
    ) else {}
    return {
        "status": status,
        "ok": ok,
        "error": str(error)[:200] if error else None,
        "r2": metrics.get("r2"),
        "converged": metrics.get("converged"),
        "numerical_rank": ident.get("numerical_rank"),
        "n_params": ident.get("n_params"),
        "condition_number": ident.get("condition_number"),
        "max_abs_correlation": ident.get("max_abs_correlation"),
        "warnings": ident.get("warnings") or payload.get("warnings"),
    }


def main() -> int:
    references = _observations_by_experiment()
    harness = h.AgentHarness("data")

    rows: list[dict[str, Any]] = []
    for experiment, reference in sorted(references.items()):
        fixed = _run(harness, ARRHENIUS_FIXED_R, reference)
        if fixed.get("status") == "Failed":
            continue  # not an Arrhenius experiment
        free = _run(harness, ARRHENIUS_ALL_FREE, reference)
        rows.append(
            {
                "experiment": experiment,
                "observations_ref": reference,
                "fixed_R": fixed,
                "all_free": free,
            }
        )

    print("=" * 100)
    print("Identifiability sensitivity: the model's fit vs the threshold that judges it")
    print("=" * 100)
    print(
        f"{'experiment':26s} {'rank':>8s} {'max|corr|':>10s} {'r2':>8s} "
        f"{'verdict@.98':>12s} {'@.985':>8s} {'@.99':>8s}"
    )
    print("-" * 100)
    for row in rows:
        fixed = row["fixed_R"]
        rank = f"{fixed.get('numerical_rank')}/{fixed.get('n_params')}"
        r2 = fixed.get("r2")
        verdicts = [
            _verdict_at({"identifiability": _ident_of(row)}, threshold)
            for threshold in THRESHOLDS
        ]
        print(
            f"{row['experiment']:26s} {rank:>8s} "
            f"{fixed.get('max_abs_correlation'):>10.4f} "
            f"{(r2 if isinstance(r2, (int, float)) else float('nan')):>8.4f} "
            f"{verdicts[0]:>12s} {verdicts[1]:>8s} {verdicts[2]:>8s}"
        )

    print()
    print("For contrast, the corpus-as-posed form (every parameter free):")
    print(f"{'experiment':26s} {'rank':>8s} {'max|corr|':>10s} {'r2':>8s}")
    print("-" * 100)
    for row in rows:
        free = row["all_free"]
        r2 = free.get("r2")
        rank = "{}/{}".format(free.get("numerical_rank"), free.get("n_params"))
        print(
            f"{row['experiment']:26s} {rank:>8s} "
            f"{(free.get('max_abs_correlation') or float('nan')):>10.4f} "
            f"{(r2 if isinstance(r2, (int, float)) else float('nan')):>8.4f}"
        )

    out = REPO_ROOT / "artifacts/identifiability_sensitivity.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2) + "\n")
    print()
    print(f"wrote {out.relative_to(REPO_ROOT)}")
    return 0


def _ident_of(row: dict[str, Any]) -> dict[str, Any]:
    fixed = row["fixed_R"]
    return {
        "numerical_rank": fixed.get("numerical_rank"),
        "n_params": fixed.get("n_params"),
        "max_abs_correlation": fixed.get("max_abs_correlation"),
    }


if __name__ == "__main__":
    raise SystemExit(main())
