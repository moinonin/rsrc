"""Rosolver adapter boundary.

RSRC orchestrates and records; Rosolver evaluates. Every action in this module
dispatches to a real ``rosolver.mcp.tools.tool_*`` function. There is no local
reimplementation of dimensional analysis, calibration, simulation, or
verification.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from rosolver.mcp import tools as rtools

ADAPTER_VERSION = "1.0.0"

# Canonical RSRC action name -> Rosolver MCP tool.
HANDLERS: dict[str, Callable[[Mapping[str, Any]], dict[str, Any]]] = {
    "capabilities": rtools.tool_capabilities,
    "dimensional_analysis": rtools.tool_check_dimensions,
    "formulation": rtools.tool_formulate,
    "validate_model": rtools.tool_validate_model,
    "calibration": rtools.tool_calibrate,
    "rank_candidates": rtools.tool_calibrate,
    "simulation": rtools.tool_simulate,
    # The stiffness diagnostic is a mode of `rosolver_verify`, selected by
    # `method: "stiffness"`. It is a separate action in the corpus, so it
    # needs its own entry even though it shares the tool.
    "stiffness_analysis": rtools.tool_verify,
    "verification": rtools.tool_verify,
    "scale_audit": rtools.tool_check_scales,
    # Solver-selection surface added by Rosolver 0.6.0 (Problem Structure
    # Analyzer). The classification is deterministic and the solver list is
    # a recommendation, not an execution: Rosolver does not bundle HiGHS,
    # OSQP, SCIP or Ipopt. See `docs/SOLVER_SELECTION.md`.
    "problem_classification": rtools.tool_classify_problem,
    "expression_classification": rtools.tool_classify_expression,
    "claim_audit": rtools.tool_audit_claims,
    "screen_candidates": rtools.tool_screen_candidates,
    "validate_results": rtools.tool_validate_results,
    "report": rtools.tool_report,
    "project": rtools.tool_project,
    "import_external": rtools.tool_import_external,
}

TOOL_NAMES = {
    "capabilities": "rosolver_capabilities",
    "dimensional_analysis": "rosolver_check_dimensions",
    "formulation": "rosolver_formulate",
    "validate_model": "rosolver_validate_model",
    "calibration": "rosolver_calibrate",
    "rank_candidates": "rosolver_calibrate",
    "simulation": "rosolver_simulate",
    "stiffness_analysis": "rosolver_verify",
    "verification": "rosolver_verify",
    "scale_audit": "rosolver_check_scales",
    "problem_classification": "rosolver_classify_problem",
    "expression_classification": "rosolver_classify_expression",
    "claim_audit": "rosolver_audit_claims",
    "screen_candidates": "rosolver_screen_candidates",
    "validate_results": "rosolver_validate_results",
    "report": "rosolver_report",
    "project": "rosolver_project",
    "import_external": "rosolver_import_external",
}


class AdapterError(RuntimeError):
    """Base class for adapter failures."""


class CapabilityError(AdapterError):
    """Raised when RSRC asks for an action Rosolver does not expose."""


class ExecutionError(AdapterError):
    """Raised when a real Rosolver call fails."""


@dataclass
class ActionEnvelope:
    action: str
    tool: str
    ok: bool
    status: str
    result: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    arguments: dict[str, Any] = field(default_factory=dict)

    def event(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "tool": self.tool,
            "ok": self.ok,
            "status": self.status,
            "error": self.error,
            "arguments": self.arguments,
            "result": self.result,
        }

    def summary(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "tool": self.tool,
            "ok": self.ok,
            "status": self.status,
            "error": self.error,
        }


class RosolverAdapter:
    """Thin, recordable facade over Rosolver's MCP tool functions."""

    def __init__(self) -> None:
        self._capabilities: dict[str, Any] | None = None

    def capabilities(self) -> dict[str, Any]:
        if self._capabilities is None:
            self._capabilities = normalize_result(rtools.tool_capabilities({}))
        return copy.deepcopy(self._capabilities)

    def supported_actions(self) -> list[str]:
        return sorted(HANDLERS)

    def execute(
        self,
        action: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        require_success: bool = False,
    ) -> ActionEnvelope:
        handler = HANDLERS.get(action)
        if handler is None:
            raise CapabilityError(
                f"Rosolver does not expose action {action!r}; available actions: {self.supported_actions()}"
            )
        args = dict(arguments or {})
        tool = TOOL_NAMES[action]
        try:
            raw = handler(args)
        except Exception as exc:  # Rosolver raises several domain exception types
            envelope = ActionEnvelope(
                action=action,
                tool=tool,
                ok=False,
                status="Failed",
                error=f"{type(exc).__name__}: {exc}",
                arguments=args,
            )
            if require_success:
                raise ExecutionError(envelope.error or "Rosolver action failed") from exc
            return envelope

        result = normalize_result(raw)
        if action == "report":
            result = _reduce_report(result)
        status = str(result.get("status", "Passed")) if isinstance(result, dict) else "Passed"
        envelope = ActionEnvelope(
            action=action,
            tool=tool,
            ok=status not in {"Failed", "Falsified", "Rejected"},
            status=status,
            result=result if isinstance(result, dict) else {"value": result},
            arguments=args,
        )
        if require_success and not envelope.ok:
            raise ExecutionError(f"Rosolver action {action!r} returned status {status!r}")
        return envelope


_VOLATILE_KEYS = {"timestamp", "timing_s", "created_at", "duration_s"}


def _reduce_report(result: dict[str, Any]) -> dict[str, Any]:
    """Keep report evidence compact: the rendered bodies are written to the
    project report files and embed volatile run metadata."""
    reduced = {
        key: value
        for key, value in result.items()
        if key not in {"markdown", "latex"}
    }
    return reduced


def normalize_result(payload: Any) -> dict[str, Any]:
    """Remove volatile metadata and keep result payloads JSON-stable."""
    if not isinstance(payload, dict):
        return {"value": payload}
    cleaned = _clean(payload)
    assert isinstance(cleaned, dict)
    return cleaned


def _clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _clean(item)
            for key, item in value.items()
            if key not in _VOLATILE_KEYS
        }
    if isinstance(value, list):
        return [_clean(item) for item in value]
    if isinstance(value, tuple):
        return [_clean(item) for item in value]
    return value
