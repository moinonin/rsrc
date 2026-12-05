"""Minimal, dependency-free loading of the project's ``.env`` file.

The repository already keeps local secrets in ``.env`` (ignored by git). This
module reads that file without overriding variables that are already exported
in the environment, and never logs or returns secret values.
"""

from __future__ import annotations

import os
from pathlib import Path


def _candidate_paths() -> list[Path]:
    candidates: list[Path] = []
    override = os.environ.get("RSRC_ENV_FILE")
    if override:
        candidates.append(Path(override).expanduser())
    # src/rsrc/llm/env.py -> repository root
    candidates.append(Path(__file__).resolve().parents[3] / ".env")
    candidates.append(Path.cwd() / ".env")
    return candidates


def load_env_file(path: Path | str | None = None) -> Path | None:
    """Load ``KEY=VALUE`` pairs from the first existing env file.

    Existing environment variables always win. Returns the file that was read,
    or ``None`` when no file exists.
    """
    candidates = [Path(path)] if path is not None else _candidate_paths()
    for candidate in candidates:
        if not candidate.is_file():
            continue
        for raw in candidate.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            if key.startswith("export "):
                key = key.removeprefix("export ").strip()
            if not key or key in os.environ:
                continue
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
                value = value[1:-1]
            os.environ[key] = value
        return candidate
    return None
