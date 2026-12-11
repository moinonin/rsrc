"""System One sequential discovery policy for Rosolo / RSRC.

Fast, deterministic, CPU-native 2-layer MLP over leak-free public problem and
trajectory-history features, paired with an epistemic escalation gate that
detects tool failures, non-identifiable calibration warnings, redundant loops,
and trajectory completion before invoking a System Two LLM.
"""

from __future__ import annotations

import collections
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rsrc.adapters.rosolver import RosolverAdapter
from rsrc.training.baselines import (
    behavior_cloning_action,
    majority_policy,
    normalize_action,
    rule_policy,
)

SYSTEM_ONE_MODEL_NAME = "system_one_mlp"
SYSTEM_ONE_FEATURE_VERSION = "sys1-mlp-1.0.0"

SYSTEM_ONE_ACTIONS: tuple[str, ...] = (
    "calibration",
    "capabilities",
    "claim_audit",
    "dimensional_analysis",
    "formulation",
    "import_external",
    "project",
    "rank_candidates",
    "report",
    "scale_audit",
    "screen_candidates",
    "simulation",
    "stop",
    "validate_model",
    "validate_results",
    "verification",
)
_ACTION_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(SYSTEM_ONE_ACTIONS)}


@dataclass(frozen=True)
class SystemOneDecision:
    """Single tactical decision emitted by System One."""

    action: str
    confidence: float
    entropy: float
    probabilities: dict[str, float]
    should_stop: bool
    escalate_to_system_two: bool
    directive: str
    prompt_hint: str | None = None
    remediation: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_public_features(state: dict[str, Any], domains: list[str]) -> np.ndarray:
    """Extract leak-free public features from a policy state.

    Deliberately ignores ``state["budget"]`` (which equals total trajectory
    length in recorded offline corpora) and ``state["terminal"]`` so the model
    generalizes identically to live open-ended agent loops.
    """
    hist_raw = state.get("history") or []
    hist = [normalize_action(entry.get("action", "")) for entry in hist_raw]

    problem = state.get("problem") or {}
    variables = problem.get("variables") or []
    roles = collections.Counter(str(v.get("role") or "") for v in variables)

    n_indep = float(roles["independent"])
    n_state = float(roles["state"])
    n_param = float(roles["parameter"])
    n_dep = float(roles["dependent"])
    n_obs = float(roles["observable"] + roles["output"] + roles["response"])
    n_vars = float(len(variables))

    is_explicit = 1.0 if n_state == 0.0 else 0.0
    is_ode = 1.0 if (n_state >= 1.0 and n_indep <= 1.0) else 0.0
    is_pde = 1.0 if (n_state >= 1.0 and n_indep >= 2.0) else 0.0

    counts = collections.Counter(hist)
    n_dim = float(counts["dimensional_analysis"])
    n_sim = float(counts["simulation"])
    n_ver = float(counts["verification"])

    expected_dims = max(n_state, 1.0)
    dim_rem = max(expected_dims - n_dim, 0.0)
    dim_done = 1.0 if n_dim >= expected_dims else 0.0
    pde_sim_rem = max(4.0 * is_pde - n_sim, 0.0)
    pde_ver_rem = max(3.0 * is_pde - n_ver, 0.0)

    step = float(len(hist))
    failed = float(
        sum(1 for e in hist_raw if e.get("ok") is False or e.get("status") == "Failed")
    )
    last_failed = (
        1.0
        if (
            hist_raw
            and (hist_raw[-1].get("ok") is False or hist_raw[-1].get("status") == "Failed")
        )
        else 0.0
    )
    has_warn = 1.0 if any(e.get("status") == "Warning" for e in hist_raw) else 0.0
    last_warn = 1.0 if (hist_raw and hist_raw[-1].get("status") == "Warning") else 0.0

    best_r2 = state.get("best_r2")
    r2_val = float(best_r2) if best_r2 is not None else 0.0
    has_r2 = 1.0 if best_r2 is not None else 0.0

    features: list[float] = [
        n_indep,
        n_state,
        n_param,
        n_dep,
        n_obs,
        n_vars,
        is_explicit,
        is_ode,
        is_pde,
        expected_dims,
        dim_rem,
        dim_done,
        pde_sim_rem,
        pde_ver_rem,
        step,
        failed,
        last_failed,
        has_warn,
        last_warn,
        r2_val,
        has_r2,
        1.0 if (has_r2 and r2_val >= 0.95) else 0.0,
        1.0 if (has_r2 and r2_val >= 0.99) else 0.0,
        1.0 if problem.get("constraints") else 0.0,
        1.0 if problem.get("assumptions") else 0.0,
    ]

    for act in SYSTEM_ONE_ACTIONS:
        c = float(counts[act])
        features.append(c)
        features.append(1.0 if c > 0.0 else 0.0)

    last1 = hist[-1] if len(hist) >= 1 else ""
    last2 = hist[-2] if len(hist) >= 2 else ""
    for act in SYSTEM_ONE_ACTIONS:
        features.append(1.0 if last1 == act else 0.0)
    for act in SYSTEM_ONE_ACTIONS:
        features.append(1.0 if last2 == act else 0.0)

    domain = str(problem.get("domain") or "")
    for dom in domains:
        features.append(1.0 if domain == dom else 0.0)

    return np.asarray(features, dtype=np.float64)


def _has_unresolved_calibration_warning(hist_raw: list[dict[str, Any]]) -> bool:
    warned = False
    for entry in hist_raw:
        act = normalize_action(str(entry.get("action") or ""))
        if act == "calibration":
            if entry.get("status") == "Warning":
                warned = True
            elif entry.get("status") == "Passed" and entry.get("ok") is not False:
                warned = False
    return warned


def _calibration_retry_count(hist_raw: list[dict[str, Any]]) -> int:
    """How many times a calibration has already been attempted."""
    return sum(
        1
        for entry in hist_raw
        if normalize_action(str(entry.get("action") or "")) == "calibration"
    )


def _last_failed_action(hist_raw: list[dict[str, Any]]) -> str | None:
    """The most recent action that failed, if it is still unresolved."""
    for entry in reversed(hist_raw):
        if entry.get("ok") is False or entry.get("status") == "Failed":
            return normalize_action(str(entry.get("action") or ""))
    return None


def _is_arrhenius_equation(equation: str) -> bool:
    """Does this equation fit the Arrhenius law ``k = A*exp(-Ea/(R*T))``?"""
    text = str(equation or "").replace(" ", "")
    if "exp" not in text or "Ea" not in text:
        return False
    return "R" in text and "T" in text


def centre_arrhenius_arguments(
    arguments: dict[str, Any],
    *,
    t_ref: float,
) -> dict[str, Any]:
    """Reparameterise an Arrhenius calibration onto an identifiable form.

    The three-parameter law ``k = A*exp(-Ea/(R*T))`` is structurally
    unidentifiable from ``k(T)`` data: in log space it is
    ``ln k = ln A - (Ea/R)/T``, a rank-2 design matrix for any data, so
    ``Ea`` and ``R`` can never be separated. The evaluator correctly returns
    ``inconclusive`` for such a fit.

    The repair is the temperature-centred form::

        k(T) = k_ref * exp[-B * (1/T - 1/T_ref)],    B = Ea/R

    which has full rank, a condition number near 1, and a maximum parameter
    correlation near 0.5 instead of 1.0. The standard pre-exponential factor
    is recovered afterwards as ``A = k_ref * exp(B / T_ref)``.

    ``T_ref`` must be inlined into the equation string: Rosolver resolves every
    free symbol in a fitted equation against the observation columns, so a
    symbolic ``T_ref`` fails with ``KeyError: Missing data columns for
    variables ['T_ref']`` and the ``constants``/``dims`` arguments do not
    satisfy it.

    The call is rebuilt as a plain single-target *fit*, not merged into
    whatever shape the original call had: ``mode`` is forced to ``single`` and
    the ranking-only keys (``relations``, ``wrt``, ``criterion``) are dropped.
    Leaving ``mode: "rank_candidates"`` in place makes Rosolver rank rather
    than fit, which returns no metrics at all and reads as "calibration
    produced no r2 metric".
    """
    repaired = dict(arguments)
    repaired["equation"] = f"k = k_ref*exp(-B*(1/T - 1/{t_ref:.4f}))"
    repaired["free_params"] = ["k_ref", "B"]
    repaired["bounds"] = {"k_ref": [100.0, 10000.0], "B": [1.0, 5000.0]}
    repaired["reference_temperature"] = {
        "symbol": "T_ref",
        "value": round(float(t_ref), 4),
        "unit": "K",
    }
    # Rebuild the call as a fit.
    repaired["mode"] = "single"
    for key in ("relations", "wrt", "criterion", "ranked"):
        repaired.pop(key, None)
    return repaired


def repair_calibration_arguments(
    arguments: dict[str, Any],
    *,
    t_ref: float | None,
) -> dict[str, Any] | None:
    """Return a repaired calibration, or ``None`` if no repair applies.

    Only the Arrhenius family is repaired, and only when the reference
    temperature is known. Anything else is left to System Two: a deterministic
    rewrite of an equation the policy does not understand would be a guess
    dressed up as a policy.
    """
    if not arguments:
        return None
    if not _is_arrhenius_equation(str(arguments.get("equation") or "")):
        return None
    if t_ref is None or not (float(t_ref) > 0.0):
        return None
    return centre_arrhenius_arguments(arguments, t_ref=float(t_ref))


def remediation_action(
    state: dict[str, Any],
    *,
    sft_executable_actions: set[str] | None = None,
    max_calibration_retries: int = 2,
) -> str | None:
    """Return the action that repairs an unresolved diagnostic, or ``None``.

    The escalation gate detects two conditions that the learned policy cannot
    act on, because the offline corpus contains no repair trajectories:

    1. **A calibration returned ``Warning``** (non-identifiable or collinear
       free parameters). The corpus's only post-Warning labels are
       ``report`` / ``rank_candidates`` / ``scale_audit`` -- downstream actions
       that cannot repair an upstream identifiability failure. The correct
       move is to re-calibrate with a repaired parameterisation.
    2. **A tool call failed.** Re-issuing the same broken call repeats the
       failure; the correct move is to return to the action that produced the
       failing arguments and rebuild them.

    This is the ROADMAP's objective 4 ("Investigate identifiability
    problems") and objective 8 ("Recover from failed tool executions"). Both
    are *re-planning* moves: the policy has to revisit an earlier stage, which
    a next-action classifier trained on forward-only corpora cannot express.

    The returned action is always checked against the executable action set;
    a repair that the governing model cannot perform is never returned.
    """
    hist_raw = state.get("history") or []
    if not hist_raw:
        return None

    allowed: set[str] | None = None
    if sft_executable_actions is not None:
        allowed = {normalize_action(a) for a in sft_executable_actions}

    def permitted(action: str) -> bool:
        return allowed is None or action in allowed

    # 1. Unresolved calibration warning -> re-calibrate with a repaired model.
    if _has_unresolved_calibration_warning(hist_raw):
        if _calibration_retry_count(hist_raw) < max_calibration_retries:
            if permitted("calibration"):
                return "calibration"
            # The governing model cannot calibrate; fall back to the next
            # stage that can still produce evidence.
            for fallback in ("rank_candidates", "scale_audit", "report"):
                if permitted(fallback):
                    return fallback

    # 2. Unresolved tool failure -> return to the failing action and rebuild.
    failed_action = _last_failed_action(hist_raw)
    if failed_action and permitted(failed_action):
        # Only retry the failing action once; a second identical failure means
        # the arguments are not recoverable by repetition.
        attempts = sum(
            1
            for entry in hist_raw
            if normalize_action(str(entry.get("action") or "")) == failed_action
        )
        if attempts <= max_calibration_retries:
            return failed_action

    return None


class SystemOnePolicy:
    """Fast 2-layer ReLU MLP policy + diagnostic escalation gate."""

    def __init__(
        self,
        *,
        domains: list[str],
        labels: list[str],
        feature_mean: np.ndarray,
        feature_scale: np.ndarray,
        w1: np.ndarray,
        b1: np.ndarray,
        w2: np.ndarray,
        b2: np.ndarray,
        temperature: float = 1.0,
        confidence_threshold: float = 0.55,
        max_calibration_retries: int = 2,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.domains = list(domains)
        self.labels = list(labels)
        self.feature_mean = np.asarray(feature_mean, dtype=np.float64)
        self.feature_scale = np.asarray(feature_scale, dtype=np.float64)
        self.w1 = np.asarray(w1, dtype=np.float64)
        self.b1 = np.asarray(b1, dtype=np.float64)
        self.w2 = np.asarray(w2, dtype=np.float64)
        self.b2 = np.asarray(b2, dtype=np.float64)
        self.temperature = max(float(temperature), 1e-3)
        self.confidence_threshold = float(confidence_threshold)
        self.max_calibration_retries = int(max_calibration_retries)
        self.metadata = dict(metadata or {})

    @classmethod
    def train(
        cls,
        transitions: list[dict[str, Any]],
        *,
        val_transitions: list[dict[str, Any]] | None = None,
        hidden_dim: int = 64,
        epochs: int = 350,
        lr: float = 1e-2,
        weight_decay: float = 1e-4,
        seed: int = 42,
        include_terminal_stop: bool = True,
        confidence_threshold: float = 0.55,
    ) -> SystemOnePolicy:
        """Fit System One MLP on RSRC-POLICY transitions (+ post-terminal stop states)."""
        if not transitions:
            raise ValueError("Cannot train SystemOnePolicy on empty transitions.")

        domains = sorted({str(t["state"]["problem"]["domain"]) for t in transitions})
        labels = list(SYSTEM_ONE_ACTIONS)
        num_classes = len(labels)

        x_rows: list[np.ndarray] = []
        y_rows: list[int] = []
        w_rows: list[float] = []

        for t in transitions:
            act = normalize_action(str(t["action"]["action"]))
            if act not in _ACTION_TO_IDX:
                continue
            x_rows.append(extract_public_features(t["state"], domains))
            y_rows.append(_ACTION_TO_IDX[act])
            reward = float(t.get("reward", 0.5))
            w_rows.append(float(np.clip(0.5 + reward, 0.25, 1.5)))

            if include_terminal_stop and t.get("terminal") and isinstance(t.get("next_state"), dict):
                x_rows.append(extract_public_features(t["next_state"], domains))
                y_rows.append(_ACTION_TO_IDX["stop"])
                w_rows.append(1.0)

        x_mat = np.vstack(x_rows)
        y_vec = np.asarray(y_rows, dtype=np.int64)
        weights = np.asarray(w_rows, dtype=np.float64)
        weights /= max(float(weights.mean()), 1e-9)

        feat_mean = x_mat.mean(axis=0)
        raw_std = x_mat.std(axis=0)
        feat_scale = np.where(raw_std > 1e-8, raw_std, 1.0)
        x_norm = (x_mat - feat_mean) / feat_scale

        in_dim = x_mat.shape[1]
        rng = np.random.default_rng(seed)
        w1 = rng.normal(0.0, math.sqrt(2.0 / in_dim), size=(in_dim, hidden_dim))
        b1 = np.zeros(hidden_dim, dtype=np.float64)
        w2 = rng.normal(0.0, math.sqrt(2.0 / hidden_dim), size=(hidden_dim, num_classes))
        b2 = np.zeros(num_classes, dtype=np.float64)

        mw1, vw1 = np.zeros_like(w1), np.zeros_like(w1)
        mb1, vb1 = np.zeros_like(b1), np.zeros_like(b1)
        mw2, vw2 = np.zeros_like(w2), np.zeros_like(w2)
        mb2, vb2 = np.zeros_like(b2), np.zeros_like(b2)
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        y_onehot = np.eye(num_classes, dtype=np.float64)[y_vec]
        n_samples = float(len(x_norm))

        for step_idx in range(1, epochs + 1):
            h_pre = x_norm @ w1 + b1
            h_act = np.maximum(h_pre, 0.0)
            logits = h_act @ w2 + b2
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)

            dlogits = (probs - y_onehot) * (weights[:, None] / n_samples)
            gw2 = h_act.T @ dlogits + weight_decay * w2
            gb2 = dlogits.sum(axis=0)
            dh = dlogits @ w2.T
            dh_pre = dh * (h_pre > 0.0)
            gw1 = x_norm.T @ dh_pre + weight_decay * w1
            gb1 = dh_pre.sum(axis=0)

            b1_corr = 1.0 - beta1**step_idx
            b2_corr = 1.0 - beta2**step_idx
            for param, grad, mom, vel in (
                (w1, gw1, mw1, vw1),
                (b1, gb1, mb1, vb1),
                (w2, gw2, mw2, vw2),
                (b2, gb2, mb2, vb2),
            ):
                mom[:] = beta1 * mom + (1.0 - beta1) * grad
                vel[:] = beta2 * vel + (1.0 - beta2) * (grad * grad)
                param -= lr * (mom / b1_corr) / (np.sqrt(vel / b2_corr) + eps)

        temp = 1.0
        if val_transitions:
            temp = _fit_temperature(
                val_transitions,
                domains=domains,
                feat_mean=feat_mean,
                feat_scale=feat_scale,
                w1=w1,
                b1=b1,
                w2=w2,
                b2=b2,
                include_terminal_stop=include_terminal_stop,
            )

        meta = {
            "model": SYSTEM_ONE_MODEL_NAME,
            "feature_version": SYSTEM_ONE_FEATURE_VERSION,
            "hidden_dim": hidden_dim,
            "input_dim": in_dim,
            "epochs": epochs,
            "learning_rate": lr,
            "weight_decay": weight_decay,
            "seed": seed,
            "training_transitions": len(transitions),
            "training_rows_with_stop": int(len(x_mat)),
            "budget_used": False,
        }
        return cls(
            domains=domains,
            labels=labels,
            feature_mean=feat_mean,
            feature_scale=feat_scale,
            w1=w1,
            b1=b1,
            w2=w2,
            b2=b2,
            temperature=temp,
            confidence_threshold=confidence_threshold,
            metadata=meta,
        )

    def _raw_logits(self, feat: np.ndarray) -> np.ndarray:
        x_norm = (feat - self.feature_mean) / self.feature_scale
        hidden = np.maximum(x_norm @ self.w1 + self.b1, 0.0)
        return (hidden @ self.w2 + self.b2) / self.temperature

    def predict_proba(self, state: dict[str, Any]) -> np.ndarray:
        """Return masked, calibrated probability vector over ``self.labels``."""
        feat = extract_public_features(state, self.domains)
        logits = self._raw_logits(feat)

        avail_raw = state.get("available_actions")
        if isinstance(avail_raw, list) and avail_raw:
            allowed = {normalize_action(str(a)) for a in avail_raw} | {"stop"}
        else:
            allowed = set(self.labels)

        masked = np.full_like(logits, -1e30)
        for idx, label in enumerate(self.labels):
            if label in allowed:
                masked[idx] = logits[idx]
        if np.all(masked <= -1e29):
            masked = logits.copy()

        masked -= float(np.max(masked))
        probs = np.exp(masked)
        probs /= float(np.sum(probs))
        return probs

    def decide(
        self,
        state: dict[str, Any],
        *,
        sft_executable_actions: set[str] | None = None,
    ) -> SystemOneDecision:
        """Produce a full tactical decision (action, stop signal, System Two escalation).

        The action is chosen in two stages:

        1. The learned MLP proposes the next action from the public state.
        2. A **remediation layer** overrides that proposal when the
           escalation gate detects a condition the corpus contains no repair
           trajectory for -- an unresolved calibration ``Warning`` or an
           unresolved tool failure. Those are *re-planning* moves (go back to
           an earlier stage), which a forward-only next-action classifier
           cannot express, so they cannot be learned from the data.

        The override is reported through ``remediation`` so a reader can tell
        a learned decision from a rule-driven one.
        """
        effective_state = state
        fold_report_to_stop = False
        norm_exec: set[str] | None = None
        if sft_executable_actions is not None:
            norm_exec = {normalize_action(a) for a in sft_executable_actions}
            fold_report_to_stop = "report" not in norm_exec
            allowed_list = sorted(norm_exec | ({"report"} if fold_report_to_stop else set()))
            effective_state = {**state, "available_actions": allowed_list}

        probs = self.predict_proba(effective_state).copy()
        if fold_report_to_stop and "report" in _ACTION_TO_IDX and "stop" in _ACTION_TO_IDX:
            rep_idx = _ACTION_TO_IDX["report"]
            stop_idx = _ACTION_TO_IDX["stop"]
            probs[stop_idx] += probs[rep_idx]
            probs[rep_idx] = 0.0

        best_idx = int(np.argmax(probs))
        action = self.labels[best_idx]
        conf = float(probs[best_idx])

        nonzero = probs[probs > 1e-12]
        raw_ent = -float(np.sum(nonzero * np.log(nonzero)))
        max_ent = math.log(max(int(np.sum(probs > 0.0)), 2))
        norm_entropy = min(max(raw_ent / max_ent, 0.0), 1.0)

        top_probs = {
            self.labels[i]: round(float(probs[i]), 6)
            for i in np.argsort(-probs)[:5]
            if probs[i] >= 1e-4
        }

        hist_raw = state.get("history") or []
        hist = [normalize_action(str(e.get("action") or "")) for e in hist_raw]
        last_failed = bool(
            hist_raw
            and (hist_raw[-1].get("ok") is False or hist_raw[-1].get("status") == "Failed")
        )
        calib_warn = _has_unresolved_calibration_warning(hist_raw)

        should_stop = action == "stop"

        escalate = False
        directive = "stop_trajectory_complete" if should_stop else "execute_next_action"
        hint: str | None = None
        remediation: str | None = None

        # --- remediation layer -------------------------------------------
        # Runs before the escalation branches so that a detected fault
        # produces an actual corrective action, not just a complaint.
        repair = remediation_action(
            state,
            sft_executable_actions=norm_exec,
            max_calibration_retries=self.max_calibration_retries,
        )
        if repair is not None and repair != action:
            remediation = repair
            action = repair
            should_stop = False
            if repair in _ACTION_TO_IDX:
                conf = float(probs[_ACTION_TO_IDX[repair]])
            top_probs = {
                self.labels[i]: round(float(probs[i]), 6)
                for i in np.argsort(-probs)[:5]
                if probs[i] >= 1e-4
            }

        if last_failed:
            escalate = True
            last_act = hist[-1] if hist else "unknown"
            directive = "escalate_tool_failure"
            if remediation is not None:
                hint = (
                    f"Previous action '{last_act}' failed. Re-run '{remediation}' with repaired "
                    f"arguments/units before advancing; do not repeat the identical call."
                )
            else:
                hint = (
                    f"Previous action '{last_act}' failed. Repair arguments/units before advancing; "
                    f"recommended recovery target: '{action}'."
                )
        elif calib_warn:
            escalate = True
            directive = "escalate_non_identifiable_calibration"
            if remediation == "calibration":
                hint = (
                    "Calibration returned Warning (collinear or non-identifiable free_params). "
                    "Re-calibrate with a repaired parameterisation: fix known physical constants "
                    "in fixed_params, or centre/reparameterize the equation (e.g. use the "
                    "identifiable ratio Ea/R and a reference temperature) before trusting "
                    "parameter recovery. Do not advance to downstream actions."
                )
            else:
                hint = (
                    "Calibration returned Warning (collinear or non-identifiable free_params). "
                    "Fix known physical constants in fixed_params or centre/reparameterize the equation "
                    "before trusting parameter recovery."
                )
        elif conf < self.confidence_threshold:
            escalate = True
            directive = "escalate_low_confidence"
            hint = (
                f"System One confidence ({conf:.2f}) is below {self.confidence_threshold:.2f}; "
                f"top candidate actions: {', '.join(f'{k}={v:.2f}' for k, v in list(top_probs.items())[:3])}."
            )
        elif remediation is not None:
            hint = f"System One is repairing an unresolved diagnostic: re-run '{remediation}'."
        elif not should_stop:
            hint = f"System One recommends next action '{action}' (p={conf:.2f})."

        return SystemOneDecision(
            action="stop" if should_stop else action,
            confidence=round(conf, 6),
            entropy=round(norm_entropy, 6),
            probabilities=top_probs,
            should_stop=should_stop,
            escalate_to_system_two=escalate,
            directive=directive,
            prompt_hint=hint,
            remediation=remediation,
        )

    def predict_action(self, state: dict[str, Any]) -> str:
        """Return the highest-probability legal canonical action."""
        probs = self.predict_proba(state)
        return self.labels[int(np.argmax(probs))]

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.metadata,
            "model": SYSTEM_ONE_MODEL_NAME,
            "feature_version": SYSTEM_ONE_FEATURE_VERSION,
            "domains": self.domains,
            "labels": self.labels,
            "temperature": self.temperature,
            "confidence_threshold": self.confidence_threshold,
            "max_calibration_retries": self.max_calibration_retries,
            "feature_mean": self.feature_mean.tolist(),
            "feature_scale": self.feature_scale.tolist(),
            "w1": self.w1.tolist(),
            "b1": self.b1.tolist(),
            "w2": self.w2.tolist(),
            "b2": self.b2.tolist(),
        }

    def save(self, path: Path | str) -> Path:
        target = Path(path)
        if target.suffix != ".json":
            target.mkdir(parents=True, exist_ok=True)
            target = target / "system_one.json"
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")
        return target

    @classmethod
    def load(cls, path: Path | str) -> SystemOnePolicy:
        target = Path(path)
        if target.is_dir():
            target = target / "system_one.json"
        payload = json.loads(target.read_text())
        if payload.get("model") != SYSTEM_ONE_MODEL_NAME:
            raise ValueError(
                f"Expected model={SYSTEM_ONE_MODEL_NAME!r}, got {payload.get('model')!r}"
            )
        meta = {
            k: v
            for k, v in payload.items()
            if k
            not in {
                "domains",
                "labels",
                "feature_mean",
                "feature_scale",
                "w1",
                "b1",
                "w2",
                "b2",
                "temperature",
                "confidence_threshold",
                "max_calibration_retries",
            }
        }
        return cls(
            domains=list(payload["domains"]),
            labels=list(payload["labels"]),
            feature_mean=np.asarray(payload["feature_mean"], dtype=np.float64),
            feature_scale=np.asarray(payload["feature_scale"], dtype=np.float64),
            w1=np.asarray(payload["w1"], dtype=np.float64),
            b1=np.asarray(payload["b1"], dtype=np.float64),
            w2=np.asarray(payload["w2"], dtype=np.float64),
            b2=np.asarray(payload["b2"], dtype=np.float64),
            temperature=float(payload.get("temperature", 1.0)),
            confidence_threshold=float(payload.get("confidence_threshold", 0.55)),
            max_calibration_retries=int(payload.get("max_calibration_retries", 2)),
            metadata=meta,
        )


def state_from_agent_item(
    item: dict[str, Any],
    steps: list[Any],
    *,
    available_actions: list[str] | None = None,
) -> dict[str, Any]:
    """Build a canonical public policy state from an SFT item and live harness steps."""
    problem_block: dict[str, Any] = {}
    messages = item.get("messages") or []
    user_msg = next((m.get("content", "") for m in messages if m.get("role") == "user"), "")
    brace_idx = user_msg.find("{")
    if brace_idx != -1:
        try:
            decoded, _ = json.JSONDecoder().raw_decode(user_msg[brace_idx:])
            if isinstance(decoded, dict):
                problem_block = decoded
        except json.JSONDecodeError:
            problem_block = {}

    prov = item.get("provenance") or {}
    domain = str(problem_block.get("domain") or prov.get("domain") or "")

    history: list[dict[str, Any]] = []
    best_r2: float | None = None
    failed = 0
    for step in steps:
        if isinstance(step, dict):
            act = str(step.get("action") or "")
            status = str(step.get("status") or "Passed")
            ok = bool(step.get("ok", status != "Failed"))
            summary = step.get("result_summary") or {}
        else:
            act = str(getattr(step, "action", ""))
            status = str(getattr(step, "status", "Passed"))
            ok = bool(getattr(step, "ok", status != "Failed"))
            summary = getattr(step, "result_summary", None) or {}
        if not ok:
            failed += 1
        if isinstance(summary, dict) and isinstance(summary.get("r2"), int | float):
            r2_val = float(summary["r2"])
            best_r2 = r2_val if best_r2 is None else max(best_r2, r2_val)
        history.append({"action": act, "status": status, "ok": ok})

    return {
        "problem": {
            "domain": domain,
            "description": str(problem_block.get("description") or ""),
            "variables": list(problem_block.get("variables") or []),
            "assumptions": list(
                problem_block.get("assumptions")
                or problem_block.get("known_assumptions")
                or []
            ),
            "constraints": list(problem_block.get("constraints") or []),
            "observations_ref": problem_block.get("observations_ref"),
        },
        "step": len(history),
        "history": history,
        "best_r2": best_r2,
        "failed_actions": failed,
        "available_actions": list(
            available_actions or RosolverAdapter().supported_actions()
        ),
        "terminal": False,
    }


def _fit_temperature(
    val_transitions: list[dict[str, Any]],
    *,
    domains: list[str],
    feat_mean: np.ndarray,
    feat_scale: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    include_terminal_stop: bool,
) -> float:
    xs: list[np.ndarray] = []
    ys: list[int] = []
    for t in val_transitions:
        act = normalize_action(str(t["action"]["action"]))
        if act in _ACTION_TO_IDX:
            xs.append(extract_public_features(t["state"], domains))
            ys.append(_ACTION_TO_IDX[act])
        if include_terminal_stop and t.get("terminal") and isinstance(t.get("next_state"), dict):
            xs.append(extract_public_features(t["next_state"], domains))
            ys.append(_ACTION_TO_IDX["stop"])
    if not xs:
        return 1.0

    x_norm = (np.vstack(xs) - feat_mean) / feat_scale
    raw_logits = np.maximum(x_norm @ w1 + b1, 0.0) @ w2 + b2
    y_arr = np.asarray(ys, dtype=np.int64)

    best_temp = 1.0
    best_nll = float("inf")
    for candidate in np.linspace(0.5, 2.5, 41):
        scaled = raw_logits / float(candidate)
        scaled -= scaled.max(axis=1, keepdims=True)
        log_probs = scaled - np.log(np.exp(scaled).sum(axis=1, keepdims=True))
        nll = -float(np.mean(log_probs[np.arange(len(y_arr)), y_arr]))
        if nll < best_nll:
            best_nll = nll
            best_temp = float(candidate)
    return round(best_temp, 4)


def _expected_calibration_error(
    confidences: list[float], correctness: list[int], n_bins: int = 10
) -> float:
    if not confidences:
        return 0.0
    conf_arr = np.asarray(confidences, dtype=np.float64)
    corr_arr = np.asarray(correctness, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(conf_arr))
    for idx in range(n_bins):
        lo, hi = bins[idx], bins[idx + 1]
        mask = (conf_arr >= lo) & (conf_arr <= hi if idx == n_bins - 1 else conf_arr < hi)
        if not np.any(mask):
            continue
        ece += (float(np.sum(mask)) / n) * abs(
            float(np.mean(corr_arr[mask])) - float(np.mean(conf_arr[mask]))
        )
    return round(ece, 6)


def _macro_f1(y_true: list[str], y_pred: list[str]) -> float:
    active_classes = sorted(set(y_true))
    if not active_classes:
        return 0.0
    f1s: list[float] = []
    for cls_name in active_classes:
        tp = sum(1 for yt, yp in zip(y_true, y_pred, strict=False) if yt == cls_name and yp == cls_name)
        fp = sum(1 for yt, yp in zip(y_true, y_pred, strict=False) if yt != cls_name and yp == cls_name)
        fn = sum(1 for yt, yp in zip(y_true, y_pred, strict=False) if yt == cls_name and yp != cls_name)
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return round(sum(f1s) / len(f1s), 6)


def evaluate_system_one(
    policy: SystemOnePolicy,
    transitions: list[dict[str, Any]],
    *,
    bc_model: dict[str, Any] | None = None,
    decisions: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Score System One against BC, rule, and majority baselines on held-out transitions."""
    majority = majority_policy(transitions)
    adapter_actions = set(RosolverAdapter().supported_actions())

    sys1_correct = 0
    bc_correct = 0
    rule_correct = 0
    maj_correct = 0
    invalid = 0
    stop_total = 0
    stop_correct = 0
    budget_invariant = 0
    discovery_success = 0
    terminal_with_decision = 0

    y_true: list[str] = []
    y_pred: list[str] = []
    confs: list[float] = []
    corrs: list[int] = []
    latencies_ms: list[float] = []
    action_counts: collections.Counter[str] = collections.Counter()

    for transition in transitions:
        truth = normalize_action(str(transition["action"]["action"]))
        action_counts[truth] += 1
        state = transition["state"]
        domain = str(state["problem"]["domain"])

        t0 = time.perf_counter()
        decision = policy.decide(state)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        pred = decision.action
        y_true.append(truth)
        y_pred.append(pred)
        hit = int(pred == truth)
        sys1_correct += hit
        confs.append(decision.confidence)
        corrs.append(hit)

        # Verify budget invariance explicitly on every transition
        mutated_state = {**state, "budget": int(state.get("budget") or 1) + 97, "terminal": True}
        if policy.predict_action(mutated_state) == pred:
            budget_invariant += 1

        if pred != "stop" and pred not in adapter_actions:
            invalid += 1

        if bc_model is not None:
            bc_correct += int(behavior_cloning_action(bc_model, state) == truth)
        rule_correct += int(rule_policy(state) == truth)
        maj_correct += int(majority.get(domain, "stop") == truth)

        if transition.get("terminal"):
            if isinstance(transition.get("next_state"), dict):
                stop_total += 1
                stop_correct += int(policy.predict_action(transition["next_state"]) == "stop")
            experiment_id = str(transition["transition_id"]).rsplit("-policy-", 1)[0]
            eval_decision = (decisions or {}).get(experiment_id)
            if eval_decision is not None:
                terminal_with_decision += 1
                discovery_success += int(eval_decision == "accepted")

    n = max(len(transitions), 1)
    acc_block: dict[str, float] = {
        "system_one": round(sys1_correct / n, 6),
        "rule": round(rule_correct / n, 6),
        "majority": round(maj_correct / n, 6),
    }
    if bc_model is not None:
        acc_block["behavior_cloning"] = round(bc_correct / n, 6)

    return {
        "transitions": len(transitions),
        "action_accuracy": acc_block,
        "macro_f1": _macro_f1(y_true, y_pred),
        "terminal_stop_accuracy": round(stop_correct / max(stop_total, 1), 6),
        "expected_calibration_error": _expected_calibration_error(confs, corrs),
        "budget_invariance_rate": round(budget_invariant / n, 6),
        "invalid_action_rate": round(invalid / n, 6),
        "discovery_success_rate": round(
            discovery_success / max(terminal_with_decision, 1), 6
        ),
        "inference_latency_ms_mean": round(
            sum(latencies_ms) / max(len(latencies_ms), 1), 4
        ),
        "action_distribution": dict(sorted(action_counts.items())),
        "model": {
            k: v
            for k, v in policy.to_dict().items()
            if k not in {"w1", "b1", "w2", "b2", "feature_mean", "feature_scale"}
        },
    }
