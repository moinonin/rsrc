"""Auto-calibrated Cliff Governor for riding high-utilization limits safely.

Designed for compute/GPU utilization, KV-cache capacity, autoscaling, smart
power/PDU envelopes, thermal limits, and SLA latency cliffs where:
  - Running too low wastes capacity / throughput.
  - Crossing the cliff (e.g. 100% utilization / OOM / thermal throttle / breaker
    trip) causes catastrophic degradation.
  - Controller hunting / whipsaw (rapid + / - oscillation around a safe mean)
    causes thrashing, latency jitter, and actuator wear even when v_alpha ~= 0.

Uses GRG's EarlyWarningSystem (3:1 Universal Calibration Law) on normalized
cliff headroom ``alpha in [0, 1]``:
  - Directional cliff rush (-v_alpha, -m_alpha) -> ``shed_fraction in (0, 1]``.
  - Whipsaw / chattering (high rho_pn_sq AND step amplitude above baseline noise
    floor) -> ``whipsaw_detected=True`` and ``gain_scale in [min_gain_scale, 1)``
    to damp controller gain / widen cooldown rather than hard-braking.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .early_warning import EarlyWarningSystem


@dataclass(frozen=True)
class CliffDecision:
    """Per-step governance output from :class:`CliffGovernor`."""

    step: int
    value: float
    alpha: float
    ewi: float
    v_alpha: float
    m_alpha: float
    rho_pn_sq: float
    warning: bool
    shed_fraction: float
    whipsaw_detected: bool
    gain_scale: float
    at_guard: bool
    reason: str


class CliffGovernor:
    """Zero-overhead, auto-calibrating cliff-riding & anti-whipsaw governor.

    Parameters
    ----------
    cliff : float
        Hard failure boundary (e.g. ``100.0`` for 100% GPU/memory utilization).
    band : float
        Width of the active upper/lower operating band below the cliff
        (e.g. ``20.0`` maps ``[80, 100]`` onto headroom ``alpha in [1, 0]``).
    direction : {"upper", "lower"}
        ``"upper"`` if exceeding ``cliff`` is failure (utilization, temp, latency);
        ``"lower"`` if dropping below ``cliff`` is failure (battery SoC, margin).
    hard_guard : float | None
        Optional hard safety ceiling/floor that forces ``shed_fraction = 1.0``.
    active_margin : float
        Minimum penetration into the cliff band before EWI shedding activates
        (fraction of ``band``, default ``0.25`` -> activates above ``cliff - 0.75*band``).
    nu : float
        Initial 3:1 Universal Calibration Law timescale parameter (``mu = 3 * nu``).
        Auto-tuned from a healthy baseline via :meth:`calibrate`.
    alpha_ema : float
        EMA smoothing factor for velocity/acceleration kinematics.
    window_size : int
        Rolling window size for EWI and SGO coupling.
    base_shed : float
        Minimum shed fraction when EWI crosses ``threshold`` (default ``0.5``).
    shed_gain : float
        Additional shed fraction per unit of ``ewi - threshold`` (default ``0.5``).
    threshold : float
        EWI warning threshold (default ``1.0`` under the 3:1 Universal Law).
    whipsaw_rho_threshold : float
        Minimum SGO gain/loss coupling ``rho_pn_sq`` in ``[0, 1]`` required to
        flag whipsaw/chattering (default ``0.45``).
    whipsaw_amp_threshold : float | None
        Minimum rolling RMS of ``|delta value|`` required to distinguish real
        whipsaw/hunting from tiny harmless sensor noise. Defaults to
        ``0.06 * band`` and is auto-calibrated by :meth:`calibrate`.
    min_gain_scale : float
        Minimum controller gain multiplier emitted during severe whipsaw
        (default ``0.35``; ``1.0`` means nominal/undamped).
    """

    def __init__(
        self,
        cliff: float = 100.0,
        band: float = 20.0,
        direction: Literal["upper", "lower"] = "upper",
        hard_guard: float | None = None,
        active_margin: float = 0.25,
        nu: float = 12.0,
        alpha_ema: float = 0.35,
        window_size: int = 12,
        base_shed: float = 0.5,
        shed_gain: float = 0.5,
        threshold: float = 1.0,
        whipsaw_rho_threshold: float = 0.45,
        whipsaw_amp_threshold: float | None = None,
        min_gain_scale: float = 0.35,
    ) -> None:
        if band <= 0:
            raise ValueError("band must be strictly positive")
        if direction not in ("upper", "lower"):
            raise ValueError("direction must be 'upper' or 'lower'")
        if not (0.0 < min_gain_scale <= 1.0):
            raise ValueError("min_gain_scale must be in (0, 1]")

        self.cliff = float(cliff)
        self.band = float(band)
        self.direction = direction
        self.hard_guard = float(hard_guard) if hard_guard is not None else None
        self.active_margin = float(active_margin)
        self.alpha_ema = float(alpha_ema)
        self.window_size = int(window_size)
        self.base_shed = float(base_shed)
        self.shed_gain = float(shed_gain)
        self.threshold = float(threshold)

        self.whipsaw_rho_threshold = float(whipsaw_rho_threshold)
        self.whipsaw_amp_threshold = (
            float(whipsaw_amp_threshold)
            if whipsaw_amp_threshold is not None
            else 0.06 * self.band
        )
        self.min_gain_scale = float(min_gain_scale)

        self.nu = float(nu)
        self.mu = 3.0 * self.nu
        self._step_count = 0
        self._prev_value: float | None = None
        self._delta_window: deque[float] = deque(maxlen=max(4, self.window_size))
        self.ewi = self._build_ewi()

    def _build_ewi(self) -> EarlyWarningSystem:
        return EarlyWarningSystem(
            window_size=self.window_size,
            alpha_ema=self.alpha_ema,
            k=4,
            mu=self.mu,
            nu=self.nu,
            lambda_=0.10,
            safety_floor=0.05,
            panic_threshold=-0.03,
            threshold=self.threshold,
        )

    def value_to_alpha(self, value: float) -> float:
        """Map raw metric value to bounded headroom ``alpha in [0, 1]``."""
        if self.direction == "upper":
            headroom = (self.cliff - float(value)) / self.band
        else:
            headroom = (float(value) - self.cliff) / self.band
        return float(max(0.0, min(1.0, headroom)))

    def _in_active_zone(self, alpha: float) -> bool:
        return alpha <= (1.0 - self.active_margin)

    def _at_hard_guard(self, value: float) -> bool:
        if self.hard_guard is None:
            return False
        if self.direction == "upper":
            return float(value) >= self.hard_guard
        return float(value) <= self.hard_guard

    def calibrate(
        self,
        baseline_values: Sequence[float],
        safety_multiplier: float = 2.5,
        min_nu: float = 2.0,
        max_nu: float = 40.0,
    ) -> float:
        """Auto-calibrate both cliff drift gain (``nu``) and whipsaw noise floor.

        1. Measures the 95th percentile of downward headroom velocity ``|v_alpha|``
           on the healthy baseline and sets ``nu = threshold / (3 * safety_multiplier * p95)``
           (3:1 Universal Calibration Law: ``mu = 3 * nu``).
        2. Measures the 95th percentile of step-to-step jitter ``|delta value|``
           on the healthy baseline and sets ``whipsaw_amp_threshold`` above that
           noise floor so tiny sensor jitter does not trigger false whipsaw alerts.

        Returns the calibrated ``nu``.
        """
        arr = [float(v) for v in baseline_values]
        if len(arr) < 5:
            raise ValueError("baseline_values must contain at least 5 samples")

        probe = self._build_ewi()
        neg_vs: list[float] = []
        for v in arr:
            r = probe.push(self.value_to_alpha(v))
            if r.v_alpha < 0.0:
                neg_vs.append(-r.v_alpha)

        noise_v = float(np.percentile(neg_vs, 95)) if neg_vs else 0.01
        v_crit = max(1e-3, safety_multiplier * noise_v)
        calibrated_nu = self.threshold / (3.0 * v_crit)
        self.nu = float(max(min_nu, min(max_nu, calibrated_nu)))
        self.mu = 3.0 * self.nu

        # Calibrate whipsaw step-amplitude floor from baseline jitter
        diffs = np.abs(np.diff(np.asarray(arr, dtype=float)))
        noise_amp = float(np.percentile(diffs, 95)) if len(diffs) > 0 else 0.0
        self.whipsaw_amp_threshold = max(0.02 * self.band, safety_multiplier * noise_amp)

        self.reset()
        return self.nu

    def reset(self) -> None:
        """Reset streaming state while preserving calibrated parameters."""
        self._step_count = 0
        self._prev_value = None
        self._delta_window.clear()
        self.ewi = self._build_ewi()

    def step(self, value: float) -> CliffDecision:
        """Process one metric observation and return a :class:`CliffDecision`."""
        self._step_count += 1
        val = float(value)
        if self._prev_value is not None:
            self._delta_window.append(val - self._prev_value)
        self._prev_value = val

        alpha = self.value_to_alpha(val)
        reading = self.ewi.push(alpha)
        rho = float(reading.rho_pn_sq)
        at_guard = self._at_hard_guard(val)

        # 1. Directional cliff protection (shed load)
        if at_guard:
            shed = 1.0
            reasons = [f"HARD_GUARD ({val:.2f} reached guard {self.hard_guard:.2f})"]
        elif reading.warning and self._in_active_zone(alpha):
            excess = max(0.0, reading.ewi - self.threshold)
            shed = min(1.0, self.base_shed + self.shed_gain * excess)
            reasons = [f"EWI_SHED (ewi={reading.ewi:.2f}, v_alpha={reading.v_alpha:+.4f})"]
        else:
            shed = 0.0
            reasons = []

        # 2. Whipsaw / chattering detection (damp controller gain, not hard brake)
        if len(self._delta_window) >= 4:
            osc_rms = float(np.sqrt(np.mean(np.square(self._delta_window))))
        else:
            osc_rms = 0.0

        whipsaw = (
            rho >= self.whipsaw_rho_threshold
            and osc_rms >= self.whipsaw_amp_threshold
        )
        if whipsaw:
            # Scale gain down smoothly as rho approaches 1.0
            span = max(1e-6, 1.0 - self.whipsaw_rho_threshold)
            severity = min(1.0, max(0.0, (rho - self.whipsaw_rho_threshold) / span))
            gain_scale = 1.0 - severity * (1.0 - self.min_gain_scale)
            gain_scale = max(self.min_gain_scale, min(1.0, gain_scale))
            reasons.append(f"WHIPSAW_DAMP (rho2={rho:.2f}, osc_rms={osc_rms:.2f})")
        else:
            gain_scale = 1.0

        return CliffDecision(
            step=self._step_count,
            value=val,
            alpha=alpha,
            ewi=float(reading.ewi),
            v_alpha=float(reading.v_alpha),
            m_alpha=float(reading.m_alpha),
            rho_pn_sq=rho,
            warning=bool(reading.warning),
            shed_fraction=float(shed),
            whipsaw_detected=whipsaw,
            gain_scale=float(gain_scale),
            at_guard=at_guard,
            reason=" | ".join(reasons) if reasons else "NOMINAL",
        )
