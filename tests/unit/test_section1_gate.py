"""Tests for the Section 1 completion gate.

The gate is the last thing that runs before a result is cited, so its own
behaviour is what matters: it must fail on a partial run, it must find a
planted absolute path, and it must not report a problem it did not find.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

from section1_gate import (  # noqa: E402
    _check_absolute_paths,
    _check_broken_links,
    _check_no_stray_processes,
)


def test_the_real_docs_have_no_absolute_paths() -> None:
    """The repository's own documents must pass the gate."""
    assert _check_absolute_paths() == []


def test_the_real_docs_have_no_broken_links() -> None:
    assert _check_broken_links() == []


def test_a_planted_absolute_path_is_found() -> None:
    """The check must actually detect the thing it claims to check."""
    import section1_gate

    original = section1_gate.DOCS
    try:
        broken = REPO_ROOT / "artifacts" / "_gate_probe.md"
        broken.write_text("see /Users/someone/Desktop/portfolio/x.md\n")
        section1_gate.DOCS = ["artifacts/_gate_probe.md"]
        problems = _check_absolute_paths()
        assert problems, "an absolute path should have been detected"
        assert "absolute path" in problems[0]
    finally:
        section1_gate.DOCS = original
        probe = REPO_ROOT / "artifacts" / "_gate_probe.md"
        if probe.exists():
            probe.unlink()


def test_a_planted_broken_link_is_found() -> None:
    import section1_gate

    original = section1_gate.DOCS
    try:
        broken = REPO_ROOT / "artifacts" / "_gate_probe.md"
        broken.write_text("[label](does/not/exist.md)\n")
        section1_gate.DOCS = ["artifacts/_gate_probe.md"]
        problems = _check_broken_links()
        assert problems, "a broken link should have been detected"
        assert "broken link" in problems[0]
    finally:
        section1_gate.DOCS = original
        probe = REPO_ROOT / "artifacts" / "_gate_probe.md"
        if probe.exists():
            probe.unlink()


def test_the_stray_process_check_is_safe_to_run() -> None:
    """It must never raise, and it must return a list."""
    problems = _check_no_stray_processes()
    assert isinstance(problems, list)
