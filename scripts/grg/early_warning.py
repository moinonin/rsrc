"""Real-time streaming early warning + intervention system.

Combines macro (AlphaMomentumTracker velocity/momentum) with micro
(rolling rho_pn_sq decoupling) into a single EWI score. Streams each
reading to a JSONL log and fires intervention callbacks on threshold
crossing — before the trend fully manifests.

Usage:
    from grg.early_warning import EarlyWarningSystem

    def my_intervention(reading):
        print(f"INTERVENTION: {reading['ewi']:.4f} at step {reading['step']}")

    ews = EarlyWarningSystem(
        intervention_fn=my_intervention,
        log_path="reports/ewi_stream.jsonl",
    )
    for value in live_feed:
        ews.push(value)
"""
import json
import os
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np

from grg.metrics import AlphaMomentumTracker, calculate_moment_sgo_metrics


@dataclass
class EWIReading:
    step: int
    timestamp: float
    alpha: float
    v_alpha: float
    m_alpha: float
    rho_pn_sq: float
    ewi: float
    warning: bool
    collapse: bool
    intervention_fired: bool


class EarlyWarningSystem:
    """Streaming early warning + intervention system.

    Parameters
    ----------
    window_size : int
        AlphaMomentumTracker window size.
    alpha_ema : float
        EMA smoothing for alpha.
    k : int
        Chunk size for rolling rho_pn_sq.
    lambda_ : float
        Weight for fragility (rho_pn_sq).
    mu : float
        Weight for negative velocity.
    nu : float
        Weight for negative momentum.
    threshold : float
        EWI threshold for intervention.
    intervention_fn : callable, optional
        Called with EWIReading when EWI crosses threshold.
    log_path : str, optional
        Path to JSONL log file for streaming output.

    Notes
    -----
    Preliminary 3:1 Universal Calibration Law (1 free parameter) for new case
    studies: normalize ``threshold=1.0``, set ``lambda_=0.10 * threshold`` (10%
    max fragility pre-charge from scale-invariant ``rho_pn_sq``), and lock
    ``mu = 3.0 * nu`` (for ``alpha_ema`` in 0.3-0.4) with ``nu ~= 0.225 /
    |v_crit|`` tuned to the domain's critical negative velocity scale. Pass
    ``input_is_delta=False`` for state-level boundary distances ``d_t`` and
    ``input_is_delta=True`` for streams already representing step deltas. See
    ``docs/GRG_ADVANCED.md``.
    """

    def __init__(
        self,
        window_size: int = 20,
        alpha_ema: float = 0.3,
        k: int = 3,
        lambda_: float = 0.10,
        mu: float = 3.0,
        nu: float = 1.0,
        safety_floor: float = 0.10,
        panic_threshold: float = -0.02,
        e_stop_horizon: float = 3.0,
        threshold: float = 1.0,
        intervention_fn: Callable | None = None,
        max_deltas: int = 200,
        thread_safe: bool = True,
        fsync_log: bool = False,
        log_path: str | None = None,
        input_is_delta: bool = False,
        max_readings: int | None = 1000,
    ):
        self.tracker = AlphaMomentumTracker(window_size=window_size, alpha_ema=alpha_ema)
        self.k = k
        self.lambda_ = lambda_
        self.mu = mu
        self.nu = nu
        self.safety_floor = safety_floor
        self.panic_threshold = panic_threshold
        self.e_stop_horizon = e_stop_horizon
        self.threshold = threshold
        self.intervention_fn = intervention_fn
        self.log_path = log_path
        self.input_is_delta = bool(input_is_delta)
        self.max_readings = max_readings

        self._deltas: deque = deque(maxlen=max_deltas)
        self._prev_alpha: float | None = None
        self._step: int = 0
        self._last_warning: bool = False
        self._readings: deque = deque(maxlen=max_readings)
        self._lock = threading.Lock() if thread_safe else None
        self._fsync_log = fsync_log

        if log_path:
            os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
            # Truncate on start
            with open(log_path, "w"):
                pass

    def _rolling_rho(self) -> float:
        """Compute rho_pn_sq over the most recent rolling window of k-step delta chunks."""
        max_window = max(self.tracker.window_size, self.k * 2)
        deltas = list(self._deltas)[-max_window:]
        if len(deltas) < self.k:
            return 0.0
        n_chunks = len(deltas) // self.k
        if n_chunks < 1:
            return 0.0
        trimmed = np.array(deltas[-(n_chunks * self.k) :]).reshape(n_chunks, self.k)
        units = [row.tolist() for row in trimmed]
        try:
            m = calculate_moment_sgo_metrics(units, utility_power=1.1)
            return float(m["rho_pn_sq"])
        except Exception:
            return 0.0

    def push(self, value: float) -> EWIReading:
        if self._lock is not None:
            with self._lock:
                return self._push(value)
        return self._push(value)

    def _push(self, value: float) -> EWIReading:
        """Push a new value through the system. Returns the EWI reading."""
        self.tracker.push(value)
        s = self.tracker.get_stats(v_panic=self.panic_threshold, floor=self.safety_floor)

        # Track deltas for rolling rho
        if self.input_is_delta:
            self._deltas.append(float(value))
        elif self._prev_alpha is not None:
            self._deltas.append(value - self._prev_alpha)
        self._prev_alpha = value

        rho = self._rolling_rho()

        # EWI components
        vel_warning = self.mu * max(0.0, -s["v_alpha"])
        mom_warning = self.nu * max(0.0, -s["m_alpha"])
        fragility = self.lambda_ * rho
        ewi = vel_warning + mom_warning + fragility

        collapse = self.tracker.should_stop(
            safety_floor=self.safety_floor, panic_threshold=self.panic_threshold, e_stop_horizon=self.e_stop_horizon
        )

        warning = ewi >= self.threshold
        intervention_fired = False

        reading = EWIReading(
            step=self._step,
            timestamp=time.time(),
            alpha=s["alpha"],
            v_alpha=s["v_alpha"],
            m_alpha=s["m_alpha"],
            rho_pn_sq=rho,
            ewi=ewi,
            warning=warning,
            collapse=collapse,
            intervention_fired=False,
        )

        # Fire intervention on threshold crossing (rising edge)
        if warning and not self._last_warning:
            reading.intervention_fired = True
            if self.intervention_fn is not None:
                try:
                    self.intervention_fn(reading)
                except Exception as e:
                    print(f"[EarlyWarning] Intervention callback error: {e}")

        self._last_warning = warning
        self._step += 1

        # Stream to log (push, not batch)
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(json.dumps(asdict(reading)) + "\n")
                f.flush()
                if self._fsync_log:
                    os.fsync(f.fileno())

        self._readings.append(reading)
        return reading

    def reset(self) -> None:
        if self._lock is not None:
            with self._lock:
                self._reset_unlocked()
                return
        self._reset_unlocked()

    def _reset_unlocked(self) -> None:
        self.tracker = AlphaMomentumTracker(window_size=self.tracker.window_size, alpha_ema=self.tracker.alpha_ema)
        self._deltas.clear()
        self._prev_alpha = None
        self._step = 0
        self._last_warning = False
        self._readings.clear()

    def push_many(self, values) -> list:
        return [self.push(float(v)) for v in values]

    def get_history(self) -> list[EWIReading]:
        return list(self._readings)

    def summary(self) -> dict:
        warnings = [r for r in self._readings if r.warning]
        interventions = [r for r in self._readings if r.intervention_fired]
        return {
            "total_steps": self._step,
            "warning_steps": len(warnings),
            "intervention_count": len(interventions),
            "first_warning_step": warnings[0].step if warnings else None,
            "max_ewi": max((r.ewi for r in self._readings), default=0.0),
            "final_alpha": self._readings[-1].alpha if self._readings else None,
        }


# ------------------------------------------------------------------
# Demo: stream exponential series through the system
# ------------------------------------------------------------------

def demo():
    import numpy as np

    def intervention_handler(reading: EWIReading):
        print(f"  >>> INTERVENTION FIRED at step {reading.step}: "
              f"EWI={reading.ewi:.4f} (alpha={reading.alpha:.4f}, "
              f"v={reading.v_alpha:.4f}, rho={reading.rho_pn_sq:.4f})")

    series = {
        "decay": [float(np.exp(-0.03 * t)) for t in range(50)],
        "growth": [float(1.0 - np.exp(-0.03 * t)) for t in range(50)],
        "zigzag": [float(0.5 * np.sin(0.3 * t)) for t in range(50)],
    }

    for name, vals in series.items():
        print(f"\n{'=' * 60}")
        print(f"  Streaming: {name}")
        print(f"{'=' * 60}")
        ews = EarlyWarningSystem(
            intervention_fn=intervention_handler,
            log_path=f"reports/ewi_{name}.jsonl",
            threshold=0.05,
        )
        for v in vals:
            ews.push(v)
        sm = ews.summary()
        print(f"  Summary: {sm['total_steps']} steps, "
              f"{sm['warning_steps']} warnings, "
              f"{sm['intervention_count']} interventions, "
              f"first warning at step {sm['first_warning_step']}, "
              f"max EWI={sm['max_ewi']:.4f}")


if __name__ == "__main__":
    demo()
