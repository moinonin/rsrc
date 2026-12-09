"""CPU-only baselines for RSRC-POLICY and RSRC-SFT evaluation.

The policy baselines (rule, majority, behavior cloning) are deterministic,
numpy-only models. The scientific-LLM baseline evaluates zero-shot prompted
open models through the Ollama Cloud client; it requires OLLAMA_API_KEY and
never fabricates metrics when the network or credentials are unavailable.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from rsrc.adapters.rosolver import RosolverAdapter

# The recorded behaviour-cloning model is a softmax regression over compact,
# public state features. Kept deliberately simple: the corpora exist to study
# tool-use policies, not to win leaderboards.
FEATURE_DIM_BASE = 8


_ACTION_ALIASES = {
    "dimensional_analysis": "dimensional_analysis",
    "check_dimensions": "dimensional_analysis",
    "formulation": "formulation",
    "formulate": "formulation",
    "validate_model": "validate_model",
    "calibration": "calibration",
    "calibrate": "calibration",
    "rank_candidates": "rank_candidates",
    "screen_candidates": "screen_candidates",
    "simulation": "simulation",
    "simulate": "simulation",
    "verification": "verification",
    "verification_gci": "verification",
    "verification_mms": "verification",
    "verification_conservation": "verification",
    "verify": "verification",
    "stiffness_analysis": "verification",
    "scale_audit": "scale_audit",
    "check_scales": "scale_audit",
    "claim_audit": "claim_audit",
    "audit_claims": "claim_audit",
    "independent_validation": "validate_results",
    "validate_results": "validate_results",
    "report": "report",
    "project": "project",
    "import_external": "import_external",
    "capabilities": "capabilities",
    "stop": "stop",
}


def normalize_action(label: str) -> str:
    """Reduce recorded labels to the canonical policy action space."""
    base = str(label).split(":")[0]
    return _ACTION_ALIASES.get(base, base)


# ---------------------------------------------------------------------------
# Policy baselines
# ---------------------------------------------------------------------------


def rule_policy(state: dict[str, Any]) -> str:
    """Hand-coded order-of-operations policy over the public state."""
    history = [normalize_action(entry.get("action", "")) for entry in state.get("history", [])]
    plan: list[str] = []
    variables = state.get("problem", {}).get("variables", [])
    if any(v.get("role") == "state" and "unit" in v for v in variables) and not any(
        v.get("unit", "").endswith("m^2/s") and v.get("role") == "parameter" for v in variables
    ):
        pass  # the rule policy is domain-agnostic; the plan below is generic
    plan = [
        "dimensional_analysis",
        "formulation",
        "calibration",
        "rank_candidates",
        "scale_audit",
        "report",
    ]
    if any(entry.get("role") == "state" for entry in variables):
        plan = [
            "dimensional_analysis",
            "simulation",
            "verification",
            "scale_audit",
            "report",
        ]
    for step in plan:
        if step not in history:
            return step
    return "stop"


def majority_policy(transitions: list[dict[str, Any]]) -> dict[str, str]:
    """Per-domain most frequent action."""
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for transition in transitions:
        domain = transition["state"]["problem"]["domain"]
        action = normalize_action(transition["action"]["action"])
        counts[domain][action] += 1
    return {domain: counter.most_common(1)[0][0] for domain, counter in counts.items()}


def _features(state: dict[str, Any], domains: list[str]) -> np.ndarray:
    history = [normalize_action(entry.get("action", "")) for entry in state.get("history", [])]
    budget = max(int(state.get("budget") or 1), 1)
    step = int(state.get("step") or 0)
    failed = int(state.get("failed_actions") or 0)
    best_r2 = state.get("best_r2")
    features = [
        step / budget,
        min(failed / max(budget, 1), 1.0),
        float(best_r2) if best_r2 is not None else 0.0,
        float(len(history)),
        1.0 if state.get("terminal") else 0.0,
    ]
    features.append(1.0 if history and history[-1] == "dimensional_analysis" else 0.0)
    features.append(1.0 if history and history[-1] in {"formulation", "simulation"} else 0.0)
    features.append(1.0 if history and history[-1] in {"calibration", "verification"} else 0.0)
    domain_onehot = [1.0 if state["problem"]["domain"] == d else 0.0 for d in domains]
    return np.array(features + domain_onehot, dtype=float)


def train_behavior_cloning(
    transitions: list[dict[str, Any]], *, epochs: int = 300, lr: float = 0.5
) -> dict[str, Any]:
    """Fit a multinomial logistic policy on public state features."""
    domains = sorted({t["state"]["problem"]["domain"] for t in transitions})
    labels = sorted({normalize_action(t["action"]["action"]) for t in transitions})
    matrix = np.vstack([_features(t["state"], domains) for t in transitions])
    targets = np.array([labels.index(normalize_action(t["action"]["action"])) for t in transitions])
    weights = np.zeros((matrix.shape[1], len(labels)))
    bias = np.zeros(len(labels))
    for _ in range(epochs):
        logits = matrix @ weights + bias
        logits -= logits.max(axis=1, keepdims=True)
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        onehot = np.zeros_like(probabilities)
        onehot[np.arange(len(targets)), targets] = 1.0
        gradient = (probabilities - onehot) / len(targets)
        weights -= lr * (matrix.T @ gradient)
        bias -= lr * gradient.sum(axis=0)
    return {
        "model": "behavior_cloning_softmax",
        "feature_version": "bc-features-1.0.0",
        "domains": domains,
        "labels": labels,
        "weights": weights.tolist(),
        "bias": bias.tolist(),
        "epochs": epochs,
        "learning_rate": lr,
        "training_examples": len(transitions),
    }


def behavior_cloning_action(model: dict[str, Any], state: dict[str, Any]) -> str:
    domains = model["domains"]
    labels = model["labels"]
    features = _features(state, domains)
    weights = np.array(model["weights"])
    bias = np.array(model["bias"])
    logits = features @ weights + bias
    return labels[int(np.argmax(logits))]


def evaluate_policy_model(
    model_dir: Path | str,
    transitions: list[dict[str, Any]],
    decisions: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Score rule, majority, and behaviour-cloning policies on held-out transitions."""
    model_path = Path(model_dir) / "policy.json"
    if not model_path.exists():
        raise FileNotFoundError(
            f"no trained policy at {model_path}; run with --train first"
        )
    model = json.loads(model_path.read_text())
    majority = majority_policy(transitions)
    adapter_actions = set(RosolverAdapter().supported_actions())

    totals = {
        "bc_correct": 0,
        "rule_correct": 0,
        "majority_correct": 0,
        "invalid": 0,
        "terminal": 0,
        "discovery_success": 0,
        "terminal_with_decision": 0,
    }
    action_counts: Counter[str] = Counter()
    for transition in transitions:
        truth = normalize_action(transition["action"]["action"])
        action_counts[truth] += 1
        state = transition["state"]
        domain = state["problem"]["domain"]
        totals["bc_correct"] += behavior_cloning_action(model, state) == truth
        totals["rule_correct"] += rule_policy(state) == truth
        totals["majority_correct"] += majority.get(domain, "stop") == truth
        totals["invalid"] += normalize_action(transition["action"]["action"]) not in adapter_actions
        if transition.get("terminal"):
            totals["terminal"] += 1
            experiment_id = str(transition["transition_id"]).rsplit("-policy-", 1)[0]
            decision = (decisions or {}).get(experiment_id)
            if decision is not None:
                totals["terminal_with_decision"] += 1
                totals["discovery_success"] += decision == "accepted"

    n = max(len(transitions), 1)
    return {
        "transitions": len(transitions),
        "action_accuracy": {
            "behavior_cloning": round(totals["bc_correct"] / n, 6),
            "rule": round(totals["rule_correct"] / n, 6),
            "majority": round(totals["majority_correct"] / n, 6),
        },
        "invalid_action_rate": round(totals["invalid"] / n, 6),
        "discovery_success_rate": round(
            totals["discovery_success"] / max(totals["terminal_with_decision"], 1), 6
        ),
        "terminal_rate": round(totals["terminal"] / n, 6),
        "action_distribution": dict(sorted(action_counts.items())),
        "model": {key: value for key, value in model.items() if key != "weights"},
    }


# ---------------------------------------------------------------------------
# Scientific-LLM zero-shot baseline (Ollama Cloud)
# ---------------------------------------------------------------------------


def _extract_json_object(text: str) -> dict[str, Any] | None:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def evaluate_llm_items(
    items: list[dict[str, Any]],
    *,
    model: str,
    limit: int | None = None,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Zero-shot evaluation over Ollama Cloud (default provider)."""
    from rsrc.llm.ollama_client import OllamaConfigError, OllamaRequestError, chat

    return _evaluate_llm(
        items,
        model=model,
        chat_fn=lambda prompt, **kwargs: chat(
            prompt, model=kwargs.get("model", model), timeout=kwargs.get("timeout", timeout)
        ),
        error_types=(OllamaConfigError, OllamaRequestError),
        limit=limit,
        timeout=timeout,
    )


def evaluate_llm_items_with(
    items: list[dict[str, Any]],
    *,
    model: str,
    provider: str,
    limit: int | None = None,
    timeout: float = 120.0,
    prompt_suffix: str = "",
    retries: int = 0,
) -> dict[str, Any]:
    """Zero-shot evaluation over an OpenAI-compatible provider (nvidia, gemini)."""
    from rsrc.llm.openai_compat import (
        OpenAICompatConfigError,
        OpenAICompatRequestError,
        chat,
    )

    return _evaluate_llm(
        items,
        model=model,
        chat_fn=lambda prompt, **kwargs: chat(
            prompt,
            model=kwargs.get("model", model),
            provider=provider,
            timeout=kwargs.get("timeout", timeout),
            retries=retries,
        ),
        error_types=(OpenAICompatConfigError, OpenAICompatRequestError),
        limit=limit,
        timeout=timeout,
        prompt_suffix=prompt_suffix,
    )


def _evaluate_llm(
    items: list[dict[str, Any]],
    *,
    model: str,
    chat_fn: Any,
    error_types: tuple[type[Exception], ...],
    limit: int | None = None,
    timeout: float = 120.0,
    prompt_suffix: str = "",
) -> dict[str, Any]:
    """Zero-shot evaluation of tool-call validity and formulation accuracy."""
    adapter_actions = set(RosolverAdapter().supported_actions())
    subset = items if limit is None else items[:limit]
    metrics: dict[str, Any] = {
        "model": model,
        "items": len(subset),
        "tool_call_validity": None,
        "tool_action_accuracy": None,
        "formulation_accuracy": None,
        "errors": [],
    }
    validity_scores: list[float] = []
    action_scores: list[float] = []
    formulation_scores: list[float] = []
    formulation_lenient: list[float] = []

    for item in subset:
        prompt = (
            f"{item['prompt']['problem']}\n\nTask: {item['prompt']['question']}\n\n"
            "Respond with a single JSON object and nothing else."
        ) + prompt_suffix
        try:
            reply = chat_fn(prompt, model=model, timeout=timeout)
        except error_types as exc:
            metrics["errors"].append(str(exc))
            continue
        payload = _extract_json_object(reply)
        kind = item["kind"]
        if kind == "tool_selection":
            reference = item["reference"]
            expected_action = str(reference.get("action", ""))
            if payload is None:
                validity_scores.append(0.0)
                action_scores.append(0.0)
                continue
            tool = str(payload.get("tool", ""))
            action = normalize_action(str(payload.get("action", tool)))
            # Accept either RSRC's adapter action names or Rosolver's own MCP
            # tool names (rosolver_check_dimensions, tool_formulate, ...): a
            # general model cannot be expected to know RSRC's internal aliases.
            known = _known_tool(tool, adapter_actions)
            validity_scores.append(1.0 if known else 0.0)
            action_scores.append(1.0 if action == normalize_action(expected_action) else 0.0)
        elif kind == "equation_recovery":
            reference_equation = str(item["reference"].get("equation", ""))
            proposed = _extract_equation(reply)
            if proposed:
                exact = _equations_compatible(proposed, reference_equation)
                formulation_scores.append(1.0 if exact else 0.0)
                # Leniency: same number of free symbols means the model found a
                # structurally plausible law but renamed variables.
                formulation_lenient.append(
                    1.0 if _same_symbol_count(proposed, reference_equation) else 0.0
                )
            else:
                formulation_scores.append(0.0)
                formulation_lenient.append(0.0)

    if validity_scores:
        metrics["tool_call_validity"] = round(sum(validity_scores) / len(validity_scores), 6)
    if action_scores:
        metrics["tool_action_accuracy"] = round(sum(action_scores) / len(action_scores), 6)
    if formulation_scores:
        metrics["formulation_accuracy"] = round(
            sum(formulation_scores) / len(formulation_scores), 6
        )
    if formulation_lenient:
        metrics["formulation_accuracy_same_symbol_count"] = round(
            sum(formulation_lenient) / len(formulation_lenient), 6
        )
    return metrics


def _same_symbol_count(proposed: str, reference: str) -> bool:
    import sympy as sp

    try:
        left = sp.sympify(proposed.split("=", 1)[1] if "=" in proposed else proposed)
        right = sp.sympify(reference.split("=", 1)[1] if "=" in reference else reference)
    except Exception:  # sympify raises several parse exception types
        return False
    return len(left.free_symbols) == len(right.free_symbols)


def _known_tool(tool: str, adapter_actions: set[str]) -> bool:
    """True when a model-named tool maps onto a Rosolver capability.

    Accepts RSRC adapter action names and Rosolver's own MCP tool names, with
    or without the ``rosolver_``/``tool_`` prefixes: a general model cannot be
    expected to know RSRC's internal aliases.
    """
    base = str(tool).strip().lower()
    for prefix in ("rosolver_", "tool_"):
        if base.startswith(prefix):
            base = base[len(prefix) :]
            break
    return normalize_action(base) in adapter_actions


def _extract_equation(text: str) -> str | None:
    match = re.search(r"([A-Za-z][A-Za-z0-9_]*\s*=\s*[^\n;]+)", text)
    return match.group(1).strip() if match else None


def _equations_compatible(proposed: str, reference: str) -> bool:
    """Structural compatibility: same dependent symbol and free-parameter set."""
    import sympy as sp

    try:
        left = sp.sympify(proposed.split("=", 1)[1] if "=" in proposed else proposed)
        right = sp.sympify(reference.split("=", 1)[1] if "=" in reference else reference)
    except Exception:  # sympify raises several parse exception types
        return False
    left_symbols = {str(s).lower() for s in left.free_symbols}
    right_symbols = {str(s).lower() for s in right.free_symbols}
    return left_symbols == right_symbols


def write_model_card(path: Path | str, payload: dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return path
