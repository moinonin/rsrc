"""Solver backends: availability, installation and dispatch.

Rosolver's Problem Structure Analyzer **recommends** solver families; it
deliberately does not bundle or execute them. This module is the other half
of that contract, and it belongs to RSRC: RSRC owns the environment, so RSRC
owns finding out which recommended backends are installed and putting the
missing ones there.

The split is intentional:

* Rosolver answers *"which solver families are mathematically able to solve
  this problem?"* (see :mod:`rosolver.problem_structure`).
* This module answers *"which of those is installed, and what do I install
  if none is?"*.

Nothing here re-implements a classification. :func:`select_solver` consumes
the ordered ``solver_recommendations`` that Rosolver emits and joins them
with a local availability probe.

Design notes
------------
* Availability is a **module import** (or, for CLI-only backends, an
  executable on ``PATH``), never a licence assumption.
* ``SciPy`` is the builtin fallback: it is already a hard dependency of
  Rosolver, so an equation system or a small NLP always has somewhere to go.
* ``install`` is explicit. It never runs implicitly from a classification;
  a caller that wants packages installed must ask for them, and the command
  is returned even when it runs, so the action is auditable.
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from rosolver.problem_structure import ProblemAnalysis

__all__ = [
    "DispatchDecision",
    "SolverBackend",
    "SOLVER_BACKENDS",
    "backend_for",
    "install",
    "install_command",
    "probe_all",
    "probe_solver",
    "select_solver",
]


@dataclass(frozen=True)
class SolverBackend:
    """How to detect and install one solver family Rosolver can recommend."""

    name: str
    kind: str  # "builtin" | "python-package" | "executable"
    module: str | None = None
    executable: str | None = None
    packages: tuple[str, ...] = ()
    license: str = ""
    note: str = ""

    def is_available(self) -> bool:
        if self.kind == "builtin":
            return True
        if self.module and importlib.util.find_spec(self.module) is not None:
            return True
        if self.executable and shutil.which(self.executable) is not None:
            return True
        return False

    def missing_packages(self) -> tuple[str, ...]:
        if self.kind == "builtin" or self.is_available():
            return ()
        return self.packages


# The registry mirrors the solver names in
# ``rosolver/problem_structure/compatibility.py``. A name Rosolver can emit
# must have an entry here, or dispatch would silently treat a real
# recommendation as uninstallable.
SOLVER_BACKENDS: dict[str, SolverBackend] = {
    "HiGHS": SolverBackend(
        name="HiGHS",
        kind="python-package",
        module="highspy",
        packages=("highspy>=1.7",),
        license="MIT",
        note="LP/MILP/QP; highspy exposes the same HiGHS core as the CLI.",
    ),
    "CBC": SolverBackend(
        name="CBC",
        kind="python-package",
        module="pulp",
        executable="cbc",
        packages=("pulp>=2.8",),
        license="EPL-2.0",
        note="PuLP wheels ship a CBC binary; a system cbc on PATH also counts.",
    ),
    "SCIP": SolverBackend(
        name="SCIP",
        kind="python-package",
        module="pyscipopt",
        packages=("pyscipopt>=5",),
        license="Apache-2.0",
        note="SCIP >= 8 is Apache-2.0; older releases were ZIB academic.",
    ),
    "OSQP": SolverBackend(
        name="OSQP",
        kind="python-package",
        module="osqp",
        packages=("osqp>=0.6",),
        license="Apache-2.0",
        note="Convex QP only; Rosolver marks it incompatible for non-convex QP.",
    ),
    "Clarabel": SolverBackend(
        name="Clarabel",
        kind="python-package",
        module="clarabel",
        packages=("clarabel>=0.6",),
        license="Apache-2.0",
        note="Conic interior-point; covers convex QP and QCQP.",
    ),
    "SCS": SolverBackend(
        name="SCS",
        kind="python-package",
        module="scs",
        packages=("scs>=3",),
        license="MIT",
        note="Operator-splitting conic solver; tolerates looser accuracy.",
    ),
    "Ipopt": SolverBackend(
        name="Ipopt",
        kind="python-package",
        module="cyipopt",
        packages=("cyipopt>=1.4",),
        license="EPL-2.0",
        note="cyipopt needs a system Ipopt library (brew/apt) in addition.",
    ),
    "SciPy": SolverBackend(
        name="SciPy",
        kind="builtin",
        module="scipy",
        license="BSD-3-Clause",
        note="Already required by Rosolver; the fallback for NLP/equation systems.",
    ),
}


@dataclass
class DispatchDecision:
    """The result of joining a Rosolver recommendation with local availability."""

    solver: str | None
    compatibility: str | None
    status: str  # "dispatch" | "dispatch_conditional" | "install_required" | "no_recommendation"
    reason: str
    condition: str | None = None
    needs_install: list[str] = field(default_factory=list)
    available: dict[str, bool] = field(default_factory=dict)
    considered: list[dict[str, str]] = field(default_factory=list)

    def as_dict(self) -> dict[str, object]:
        return {
            "solver": self.solver,
            "compatibility": self.compatibility,
            "status": self.status,
            "reason": self.reason,
            "condition": self.condition,
            "needs_install": list(self.needs_install),
            "available": dict(self.available),
            "considered": list(self.considered),
        }


def backend_for(name: str) -> SolverBackend | None:
    return SOLVER_BACKENDS.get(name)


def probe_solver(name: str) -> bool:
    """True when the named backend can actually be imported or executed."""
    backend = SOLVER_BACKENDS.get(name)
    if backend is None:
        return False
    return backend.is_available()


def probe_all() -> dict[str, bool]:
    return {name: backend.is_available() for name, backend in SOLVER_BACKENDS.items()}


def install_command(names: Sequence[str]) -> list[str]:
    """The ``pip install`` argv that would add the named backends' packages.

    Packages are de-duplicated in first-seen order. An unknown solver name or
    a builtin raises, because silently skipping either would make an install
    look successful when the backend is still absent.
    """
    packages: list[str] = []
    for name in names:
        backend = SOLVER_BACKENDS.get(name)
        if backend is None:
            raise KeyError(f"unknown solver backend {name!r}; known: {sorted(SOLVER_BACKENDS)}")
        if backend.kind == "builtin":
            raise ValueError(f"{name} is built in and cannot be installed")
        for package in backend.packages:
            if package not in packages:
                packages.append(package)
    return [sys.executable, "-m", "pip", "install", *packages]


def install(names: Iterable[str], *, run: bool = False) -> dict[str, object]:
    """Optionally install the named backends.

    ``run=False`` (the default) only returns the command. Implicit network
    installs are a bad default for a tool that may be called from an agent
    loop, and the caller should be able to log the exact command before it
    executes.
    """
    argv = install_command(list(names))
    result: dict[str, object] = {"command": argv, "run": run, "returncode": None}
    if run:
        completed = subprocess.run(argv, check=False)
        result["returncode"] = completed.returncode
    return result


def _recommendations(analysis: ProblemAnalysis) -> list[dict[str, str]]:
    return [
        {
            "solver": rec.solver,
            "compatibility": rec.compatibility.value,
            "reason": rec.reason,
            "condition": rec.condition or "",
        }
        for rec in analysis.solver_recommendations
    ]


def select_solver(
    analysis: ProblemAnalysis,
    *,
    availability: Mapping[str, bool] | None = None,
    prefer: Sequence[str] = (),
) -> DispatchDecision:
    """Choose the solver to dispatch, or the packages to install first.

    The rule, in order:

    1. first **compatible** recommendation that is available;
    2. if a compatible recommendation exists but none is installed, ask for
       its install (``install_required``);
    3. first **conditional** recommendation that is available;
    4. otherwise ask for the conditional install;
    5. no recommendation at all -> ``no_recommendation``.

    An **incompatible** recommendation is never selected, installed or
    suggested, even when it is the only installed backend. That is the whole
    point of Rosolver reporting it explicitly.
    """
    recs = _recommendations(analysis)
    if not recs:
        return DispatchDecision(
            solver=None,
            compatibility=None,
            status="no_recommendation",
            reason="Rosolver returned no solver recommendations for this classification.",
            available={},
            considered=[],
        )

    available = dict(availability) if availability is not None else probe_all()
    prefer_index = {name: index for index, name in enumerate(prefer)}

    def order(item: dict[str, str]) -> tuple[int, int]:
        return (prefer_index.get(item["solver"], len(prefer_index)), recs.index(item))

    considered = [
        {
            "solver": rec["solver"],
            "compatibility": rec["compatibility"],
            "available": str(available.get(rec["solver"], False)).lower(),
        }
        for rec in recs
    ]

    for level, status in (("compatible", "dispatch"), ("conditional", "dispatch_conditional")):
        candidates = [rec for rec in recs if rec["compatibility"] == level]
        candidates.sort(key=order)
        for rec in candidates:
            if available.get(rec["solver"], False):
                return DispatchDecision(
                    solver=rec["solver"],
                    compatibility=level,
                    status=status,
                    reason=rec["reason"],
                    condition=rec["condition"] or None,
                    available=available,
                    considered=considered,
                )
        if candidates:
            missing: list[str] = []
            for rec in candidates:
                backend = SOLVER_BACKENDS.get(rec["solver"])
                if backend is not None:
                    for package in backend.missing_packages():
                        if package not in missing:
                            missing.append(package)
            if missing:
                return DispatchDecision(
                    solver=None,
                    compatibility=level,
                    status="install_required",
                    reason=(
                        f"No {level} solver is installed. Install one of: "
                        + ", ".join(rec["solver"] for rec in candidates)
                    ),
                    condition=candidates[0]["condition"] or None,
                    needs_install=missing,
                    available=available,
                    considered=considered,
                )

    return DispatchDecision(
        solver=None,
        compatibility=None,
        status="no_recommendation",
        reason="Every recommended solver is incompatible and no installable backend exists.",
        available=available,
        considered=considered,
    )
