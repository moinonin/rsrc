from __future__ import annotations

import json
from pathlib import Path

from rsrc.cli import main
from rsrc.registry.loader import SeedRegistry

SEEDS = Path(__file__).resolve().parents[2] / "data" / "seeds"


def test_cli_generate_stats_quality(tmp_path: Path, capsys) -> None:
    seed_count = len(SeedRegistry(SEEDS).load_all())
    assert (
        main(
            [
                "--data-root",
                str(tmp_path),
                "generate",
                "--all",
                "--count",
                "2",
                "--seeds-root",
                str(SEEDS),
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["count"] == seed_count * 2

    assert main(["--data-root", str(tmp_path), "stats", "--json"]) == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats["experiments"] == seed_count * 2
    assert stats["seeds"] == seed_count

    assert main(["--data-root", str(tmp_path), "quality", "--dataset", str(tmp_path), "--json"]) == 0
    quality = json.loads(capsys.readouterr().out)
    assert quality["ok"] is True


def test_cli_invalid_seed_returns_nonzero(tmp_path: Path, capsys) -> None:
    assert (
        main(
            [
                "--data-root",
                str(tmp_path),
                "seeds",
                "validate",
                "does_not_exist",
                "--seeds-root",
                str(SEEDS),
                "--json",
            ]
        )
        == 1
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["valid"] is False
