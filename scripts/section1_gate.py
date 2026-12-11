"""The Section 1 completion gate.

Checks the things that must hold before the Section 1 results can be
cited, and fails loudly if any of them does not. It is the same list as
the one in `AGENTS.md`, applied to this programme's artefacts.

Run:
    .venv/bin/python scripts/section1_gate.py
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

DOCS = [
    "docs/SECTION1_ADAPTER_NOTES.md",
    "docs/SYSTEM-ONE-DECISION.md",
    "artifacts/system_one/MODEL_CARD.md",
]

# A complete arm run has all 52 items. A partial run means the benchmark
# is still going and the numbers in the table are provisional.
COMPLETE_ITEMS = 52


def _check_absolute_paths() -> list[str]:
    failures = []
    pattern = re.compile(r"/Users/[A-Za-z0-9_.-]+/|/home/[A-Za-z0-9_.-]+/")
    for doc in DOCS:
        path = REPO_ROOT / doc
        if not path.exists():
            failures.append(f"{doc}: missing")
            continue
        text = path.read_text()
        hits = pattern.findall(text)
        if hits:
            failures.append(f"{doc}: {len(hits)} absolute path(s)")
    return failures


def _check_broken_links() -> list[str]:
    failures = []
    for doc in DOCS:
        path = REPO_ROOT / doc
        if not path.exists():
            continue
        text = path.read_text()
        for match in re.finditer(r"\]\(([^)#]+?)(#[^)]*)?\)", text):
            target = match.group(1)
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            if not (path.parent / target).resolve().exists():
                failures.append(f"{doc}: broken link -> {target}")
    return failures


def _check_arm_runs() -> list[str]:
    """Every arm must be a complete 52-item run before its number is cited."""
    failures = []
    arms = {
        "arm B": "artifacts/bench_agent_base.jsonl",
        "arm D": "artifacts/bench_subq_agent_test.jsonl",
        "arm E": "artifacts/bench_agent_sft.jsonl",
        "arm D + System One": "artifacts/bench_subq_agent_sys1_test.jsonl",
    }
    for label, relative in arms.items():
        path = REPO_ROOT / relative
        if not path.exists():
            failures.append(f"{label}: no artifact at {relative}")
            continue
        records = [
            json.loads(line)
            for line in path.read_text().splitlines()
            if line.strip()
        ]
        if len(records) != COMPLETE_ITEMS:
            failures.append(
                f"{label}: {len(records)}/{COMPLETE_ITEMS} items "
                "-- the run is incomplete and its number is provisional"
            )
    return failures


def _check_no_stray_processes() -> list[str]:
    """No benchmark may still be running when the results are final."""
    failures = []
    try:
        output = subprocess.run(
            ["ps", "-Ao", "command="],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return failures
    for line in output.splitlines():
        if "scripts/benchmark_rsrc.py" in line and "ps -Ao" not in line:
            failures.append(f"a benchmark is still running: {line.strip()[:100]}")
    return failures


def _check_cited_claims() -> list[str]:
    """Every checkable number cited in §13.6.13 must match the artifacts.

    A prose number cannot be regenerated, so it can silently drift. The
    verification script extracts the checkable claims and asserts them
    against the data; the gate runs it.
    """
    import subprocess

    result = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "verify_section1_claims.py"),
        ],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        cwd=REPO_ROOT,
    )
    if result.returncode == 0:
        return []
    return [
        "a §13.6.13 claim does not match the artifacts: "
        + (result.stdout.strip().splitlines() or ["see the output"])[-1]
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="skip the arm-completeness check (for a run in progress)",
    )
    args = parser.parse_args(argv)

    checks = [
        ("no absolute local paths in the docs", _check_absolute_paths),
        ("no broken relative links in the docs", _check_broken_links),
        ("no benchmark left running", _check_no_stray_processes),
        ("every cited §13.6.13 claim matches the artifacts", _check_cited_claims),
    ]
    if not args.allow_incomplete:
        checks.append(("every arm run is complete", _check_arm_runs))

    failures: list[str] = []
    for label, check in checks:
        problems = check()
        if problems:
            failures.extend(f"{label}: {problem}" for problem in problems)
            print(f"FAIL  {label}")
            for problem in problems:
                print(f"        {problem}")
        else:
            print(f"ok    {label}")

    print()
    if failures:
        print(f"{len(failures)} problem(s). The Section 1 results are not citable yet.")
        return 1
    print("The Section 1 gate passes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
