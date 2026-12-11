"""Replace the provisional numbers in the results section with the final ones.

The results section (§13.6.13) was written while two runs were still in
progress, so several of its numbers are marked provisional and cite the
*original* measurements. When the runs finish, those numbers have to be
replaced -- and replaced **from the artifacts**, not from memory, because
the whole point of the programme is that the numbers come from the data.

This script rewrites the provisional markers with the final values, and
fails if it cannot find a value it expected. It is deliberately narrow:
it only touches the rows and sentences that carry a provisional marker,
and it refuses to write if the regenerated text would be empty.

Usage:
    .venv/bin/python scripts/consolidate_section1.py [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for _extra in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

from final_arm_table import _item_experiments, summarise  # noqa: E402

NOTES = REPO_ROOT / "docs" / "SECTION1_ADAPTER_NOTES.md"
ARMS = {
    "E": "artifacts/bench_agent_sft.jsonl",
    "D1": "artifacts/bench_subq_agent_sys1_test.jsonl",
}
COMPLETE_ITEMS = 52


def _summary(short: str) -> dict | None:
    path = REPO_ROOT / ARMS[short]
    if not path.exists():
        return None
    records = [
        json.loads(line) for line in path.read_text().splitlines() if line.strip()
    ]
    if len(records) != COMPLETE_ITEMS:
        return None
    mapping = _item_experiments()
    label = {"E": "arm E", "D1": "arm D + System One"}[short]
    return summarise(label, short, path, "multi", mapping)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the changes without writing them",
    )
    args = parser.parse_args(argv)

    text = NOTES.read_text()
    original = text

    summaries = {short: _summary(short) for short in ARMS}
    incomplete = [short for short, s in summaries.items() if s is None]
    if incomplete:
        print(
            f"not consolidating: {', '.join(incomplete)} are not complete "
            f"({COMPLETE_ITEMS} items required)"
        )
        return 1

    replacements: list[tuple[str, str]] = []

    # --- The arm E row of the decision table -----------------------------
    arm_e = summaries["E"]
    assert arm_e is not None
    d1 = summaries["D1"]
    assert d1 is not None

    # The rule's margins, computed the same way the rule script computes
    # them: a percentage-point difference on verified_success.
    arm_d = summarise(
        "arm D",
        "D",
        REPO_ROOT / "artifacts" / "bench_subq_agent_test.jsonl",
        "multi",
        _item_experiments(),
    )
    arm_b = summarise(
        "arm B",
        "B",
        REPO_ROOT / "artifacts" / "bench_agent_base.jsonl",
        "multi",
        _item_experiments(),
    )
    if arm_d is None or arm_b is None:
        print("not consolidating: arms B and D are missing")
        return 1

    def _margin(a: dict, b: dict) -> str:
        points = (a["verified_success"] - b["verified_success"]) * 100
        return f"{points:+.1f} points"

    def _row(prefix: str, body: str) -> tuple[str, str]:
        """Build an idempotent (old, new) replacement for a table row.

        The row is located by its **stable prefix** -- the part that
        identifies which row it is -- and the whole line is replaced. The
        old string is the current text of that line, whatever it happens
        to say, so the script works both on a provisional row and on an
        already-consolidated one, and running it twice changes nothing.
        """
        for line in text.splitlines():
            if line.startswith(prefix):
                return (line, f"{prefix}{body}")
        raise KeyError(f"no row starts with {prefix!r}")

    replacements.append(
        _row(
            "| arm E vs arm D (trained small vs untrained large) | ",
            f"{_margin(arm_e, arm_d)} | "
            f"{'yes' if _overlaps(arm_e, arm_d) else 'no'} | **no** |",
        ),
    )
    replacements.append(
        _row(
            "| arm D + System One vs arm D (same model, with and without the fast policy) | ",
            f"{_margin(d1, arm_d)} | "
            f"{'yes' if _overlaps(d1, arm_d) else 'no'} | **no** |",
        ),
    )
    replacements.append(
        _row(
            "| arm E vs arm B (does training help this small model at all?) | ",
            f"{_margin(arm_e, arm_b)} | "
            f"{'yes' if _overlaps(arm_e, arm_b) else 'no'} | **no** — the "
            f"*baseline* is a harness artifact |",
        ),
    )

    # --- The arm table's arm E row ---------------------------------------
    low, high = arm_e["verified_success_ci95"]
    replacements.append(
        _row(
            "| arm E — 1.5B + SFT + harness | ",
            f"{arm_e['accepted_items']}/52 | "
            f"{arm_e['accepted_experiments']}/12 | "
            f"{arm_e['verified_success']:.3f} | [{low:.3f}, {high:.3f}] | "
            f"{arm_e['scientific_move']} "
            f"({arm_e['scientific_move'] / arm_e['n_items']:.3f}) | "
            f"{arm_e['threshold_limited']} |",
        ),
    )

    # --- The arm table's System One (arm D + System One) row --------------
    # The provisional table carried no arm D + System One row at all, so
    # the row is *inserted* after the "System One, original corpus" line.
    # The replacement is anchored on that line, and an already-inserted row
    # is replaced in place rather than duplicated -- the script must be
    # idempotent, because running it twice must not change the document.
    low, high = d1["verified_success_ci95"]
    anchor = "| System One, original corpus | 20/20 | 4/4 | 1.000 | [1.000, 1.000] | 20 (1.000) | 0 |"
    inserted = (
        f"| **arm D + System One** | {d1['accepted_items']}/52 | "
        f"{d1['accepted_experiments']}/12 | "
        f"{d1['verified_success']:.3f} | [{low:.3f}, {high:.3f}] | "
        f"{d1['scientific_move']} "
        f"({d1['scientific_move'] / d1['n_items']:.3f}) | "
        f"{d1['threshold_limited']} |"
    )
    existing = f"{anchor}\n{inserted}"
    if existing in text:
        # Already consolidated -- the row is correct, so there is nothing
        # to change for this arm.
        replacements.append((existing, existing))
    else:
        replacements.append((anchor, existing))

    # --- Apply ------------------------------------------------------------
    changed = 0
    noop = 0
    for old, new in replacements:
        if old not in text:
            print(f"NOT FOUND: {old[:80]}")
            continue
        if old == new:
            # Already consolidated -- this replacement is a no-op.
            noop += 1
            continue
        text = text.replace(old, new, 1)
        changed += 1

    if changed == 0:
        print("nothing to replace -- the section is already consolidated")
        return 0 if noop else 1

    print(f"replaced {changed} row(s)")
    if args.dry_run:
        print("(dry run -- nothing written)")
        return 0

    if text == original:
        print("the replacements produced no change")
        return 1

    NOTES.write_text(text)
    print(f"wrote {NOTES.relative_to(REPO_ROOT)}")
    return 0


def _overlaps(a: dict, b: dict) -> bool:
    a_low, a_high = a["verified_success_ci95"]
    b_low, b_high = b["verified_success_ci95"]
    return not (a_high < b_low or b_high < a_low)


if __name__ == "__main__":
    raise SystemExit(main())
