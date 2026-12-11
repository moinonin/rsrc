#!/usr/bin/env python3
"""Publish a trained LoRA adapter to the Hugging Face Hub.

The repository owns the artifact; the Hub is only a mirror. This script
therefore refuses to invent anything it cannot verify on disk:

* only the three adapter files are uploaded (``adapter_config.json``,
  ``adapter_model.safetensors``, ``README.md``);
* full ``*.pt`` checkpoints, datasets and logs are never uploaded;
* it requires ``HF_TOKEN`` in the environment and fails closed;
* ``--dry-run`` resolves and prints the target without touching the network.

Usage:

    export HF_TOKEN=hf_...
    .venv/bin/python scripts/push_adapter_to_hub.py \
        --adapter artifacts/sft_v02/final_adapter \
        --repo-id <user-or-org>/qwen2.5-coder-1.5b-rsrc-sft \
        --private

Omit ``--repo-id`` to read it from the adapter's ``README.md`` front matter
(a ``repo_id:`` key), so the model card and the upload target agree.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

REQUIRED_FILES = ("adapter_config.json", "adapter_model.safetensors", "README.md")
ALLOWED_SUFFIXES = {".json", ".safetensors", ".md"}


def _read_repo_id(card: Path) -> str | None:
    if not card.exists():
        return None
    text = card.read_text(encoding="utf-8")
    match = re.search(r"^repo_id:\s*(\S+)\s*$", text, flags=re.MULTILINE)
    return match.group(1) if match else None


def _check_adapter(directory: Path) -> list[str]:
    problems: list[str] = []
    if not directory.is_dir():
        return [f"not a directory: {directory}"]
    for name in REQUIRED_FILES:
        if not (directory / name).exists():
            problems.append(f"missing {name}")
    unexpected = [
        path.name
        for path in directory.rglob("*")
        if path.is_file() and path.suffix not in ALLOWED_SUFFIXES
    ]
    for name in unexpected[:5]:
        problems.append(f"refusing to upload unexpected file: {name}")
    if len(unexpected) > 5:
        problems.append(f"... and {len(unexpected) - 5} more unexpected files")
    config = directory / "adapter_config.json"
    if config.exists():
        try:
            data = json.loads(config.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            problems.append(f"adapter_config.json is not valid JSON: {exc}")
        else:
            if data.get("peft_type") != "LORA":
                problems.append("adapter_config.json is not a LoRA adapter")
            if not data.get("base_model_name_or_path"):
                problems.append("adapter_config.json has no base_model_name_or_path")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--adapter",
        type=Path,
        default=Path("artifacts/sft_v02/final_adapter"),
        help="adapter directory containing the three PEFT files",
    )
    parser.add_argument("--repo-id", default=None, help="<user-or-org>/<repo-name>")
    parser.add_argument("--private", action="store_true", help="create a private repo")
    parser.add_argument("--dry-run", action="store_true", help="validate and print only")
    parser.add_argument("--message", default="Upload RSRC LoRA adapter")
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parent.parent
    adapter = args.adapter if args.adapter.is_absolute() else root / args.adapter

    problems = _check_adapter(adapter)
    if problems:
        for problem in problems:
            print(f"error: {problem}", file=sys.stderr)
        return 2

    repo_id = args.repo_id or _read_repo_id(adapter / "README.md")
    if not repo_id:
        print(
            "error: no --repo-id given and README.md has no `repo_id:` front-matter key",
            file=sys.stderr,
        )
        return 2

    files = sorted(str(p.relative_to(adapter)) for p in adapter.rglob("*") if p.is_file())
    print(f"adapter : {adapter}")
    print(f"repo_id : {repo_id}")
    print(f"private : {args.private}")
    print("files   :")
    for name in files:
        size = (adapter / name).stat().st_size
        print(f"  {name}  ({size / 1e6:.1f} MB)")

    if args.dry_run:
        print("dry-run: nothing uploaded")
        return 0

    token = os.environ.get("HF_TOKEN")
    if not token:
        print("error: HF_TOKEN is not set; refusing to upload", file=sys.stderr)
        return 2

    try:
        from huggingface_hub import HfApi
    except ImportError:
        print("error: huggingface_hub is not installed (`pip install huggingface_hub`)", file=sys.stderr)
        return 2

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=args.private, exist_ok=True)
    commit = api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(adapter),
        allow_patterns=list(REQUIRED_FILES),
        commit_message=args.message,
    )
    print(f"uploaded: {repo_id} @ {commit.commit_id}")
    print(f"url     : https://huggingface.co/{repo_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
