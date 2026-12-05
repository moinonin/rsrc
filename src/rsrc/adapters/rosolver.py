"""Rosolver adapter boundary.

RSRC orchestrates and records; Rosolver evaluates. Every action in this module
dispatches to a real ``rosolver.mcp.tools.tool_*`` function. There is no local
reimplementation of dimensional analysis, calibration, simulation, or
verification.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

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
    "verification": rtools.tool_verify,
    "scale_audit": rtools.tool_check_scales,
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
    "verification": "rosolver_verify",
    "scale_audit": "rosolver_check_scales",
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
