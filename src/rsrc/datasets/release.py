"""Immutable dataset release export: ``rsrc export --version 0.1.0``.

Produces ``data/releases/rsrc-v<version>/{sft,policy,eval}`` with manifests,
a machine-readable MANIFEST.json (versions, file hashes, counts), a quality
report, a dedup report, and a data card. Releases are immutable: the export
refuses to overwrite an existing release directory.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from rsrc import GENERATOR_VERSION, SCHEMA_VERSION
from rsrc.adapters.rosolver import ADAPTER_VERSION
from rsrc.datasets.builder import build_corpus
from rsrc.datasets.splits import assign_splits, duplicate_families
from rsrc.registry.loader import SeedRegistry, seed_hash
from rsrc.storage.io import read_jsonl, write_json

EVALUATION_VERSION = "1.0.0"


class ReleaseError(RuntimeError):
    pass


def export_release(
    data_root: Path | str,
    version: str,
    seeds_root: Path | str = "data/seeds",
) -> dict[str, Any]:
    root = Path(data_root)
    release = root / "releases" / f"rsrc-v{version}"
    if release.exists():
        raise ReleaseError(f"release already exists (immutable): {release}")
    staging = release.with_name(release.name + ".staging")
    if staging.exists():
        shutil.rmtree(staging)

    exports: list[dict[str, Any]] = []
    for target, subdir in (("sft", "sft"), ("policy", "policy"), ("eval", "eval")):
        out = staging / subdir
        results = build_corpus(
            root, target, out, dataset_version=version, seeds_root=seeds_root  # type: ignore[arg-type]
        )
        for result in results:
            exports.append(
                {
                    "target": result.target,
                    "file": str(result.path.relative_to(staging)),
                    "manifest": str(result.manifest_path.relative_to(staging)),
                    "count": result.count,
                }
            )

    # Splits and leakage audit over the final catalog.
    registry = SeedRegistry(seeds_root)
    seeds = registry.load_all()
    split_map = assign_splits(seeds)
    eval_seeds = {seed for seed, split in split_map.items() if split == "eval"}
    training_seeds = set(split_map) - eval_seeds

    # Held-out policy transitions and evaluation decisions for the eval suites.
    from rsrc.training.policy import build_policy

    eval_records = read_jsonl(root / "raw" / "experiments.jsonl")
    policy_rows: list[dict[str, Any]] = []
    decision_rows: list[dict[str, Any]] = []
    for record in eval_records:
        if record["seed_id"] not in eval_seeds or not record.get("trajectory"):
            continue
        ref = str(record["trajectory"][0]["result_ref"]).split("#")[0]
        events_path = root / ref
        if not events_path.exists():
            continue
        events = [json.loads(line) for line in events_path.read_text().splitlines() if line.strip()]
        policy_rows.extend(
            [transition.model_dump(mode="json") for transition in build_policy(record, events)]
        )
        decision = (record.get("evaluation") or {}).get("decision") or {}
        if decision:
            decision_rows.append(
                {
                    "experiment_id": record["experiment_id"],
                    "decision": decision.get("decision"),
                    "reason": decision.get("reason"),
                }
            )
    (staging / "eval" / "policy.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in policy_rows)
    )
    if decision_rows:
        (staging / "eval" / "evaluation.jsonl").write_text(
            "".join(
                json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
                for row in decision_rows
            )
        )
    exports.append(
        {
            "target": "policy-eval",
            "file": "eval/policy.jsonl",
            "manifest": "",
            "count": len(policy_rows),
        }
    )

    leakage = _leakage_audit(staging, eval_seeds, training_seeds)

    dedup = duplicate_families(seeds)
    file_hashes = _file_hashes(staging)

    manifest = {
        "release": {"name": "rsrc", "version": version},
        "schema_version": SCHEMA_VERSION,
        "generator_version": GENERATOR_VERSION,
        "adapter_version": ADAPTER_VERSION,
        "rosolver_version": "0.2.0",
        "evaluation_version": EVALUATION_VERSION,
        "seed_registry_hash": seed_hash(seeds),
        "seed_count": len(seeds),
        "splits": {
            "counts": _split_counts(split_map),
            "by_seed": dict(sorted(split_map.items())),
        },
        "exports": exports,
        "file_hashes": file_hashes,
        "duplicate_families": {fp: ids for fp, ids in sorted(dedup.items())},
        "leakage_audit": leakage,
    }
    write_json(staging / "MANIFEST.json", manifest)
    (staging / "QUALITY.md").write_text(_quality_markdown(staging, manifest, seeds) + "\n")
    (staging / "DATA_CARD.md").write_text(_data_card(version, split_map, seeds) + "\n")
    staging.rename(release)
    return {
        "release": str(release),
        "exports": exports,
        "leakage": leakage,
        "duplicate_families": len(dedup),
        "files": len(file_hashes),
    }


def load_release(path: Path | str) -> dict[str, Any]:
    return json.loads((Path(path) / "MANIFEST.json").read_text())


def _leakage_audit(
    staging: Path, eval_seeds: set[str], training_seeds: set[str]
) -> dict[str, Any]:
    incidents: list[str] = []
    sft_seed_ids: set[str] = set()
    for name in ("sft/sft.jsonl", "policy/policy.jsonl"):
        path = staging / name
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            row = json.loads(line)
            seed_id = (row.get("provenance") or {}).get("seed_id")
            if seed_id:
                sft_seed_ids.add(seed_id)
            if seed_id in eval_seeds:
                incidents.append(f"{name}: eval family {seed_id}")
    overlap = sft_seed_ids & eval_seeds
    return {
        "eval_families": len(eval_seeds),
        "training_families": len(training_seeds),
        "overlap": sorted(overlap),
        "incidents": incidents,
        "clean": not incidents and not overlap,
    }


def _split_counts(split_map: dict[str, str]) -> dict[str, int]:
    counts: dict[str, int] = {"train": 0, "validation": 0, "test": 0, "eval": 0}
    for split in split_map.values():
        counts[split] = counts.get(split, 0) + 1
    return dict(sorted(counts.items()))


def _file_hashes(staging: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for path in sorted(staging.rglob("*")):
        if path.is_file():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            hashes[path.relative_to(staging).as_posix()] = "sha256:" + digest
    return hashes


def _read_counts(staging: Path, name: str) -> dict[str, Any]:
    manifest_path = staging / name
    if not manifest_path.exists():
        return {}
    payload = json.loads(manifest_path.read_text())
    return payload.get("quality", {})


def _quality_markdown(staging: Path, manifest: dict[str, Any], seeds: list) -> str:
    experiments = read_jsonl(Path("data") / "raw" / "experiments.jsonl")
    total = len(experiments)
    with_trajectory = sum(1 for r in experiments if r.get("trajectory"))
    evaluated = sum(1 for r in experiments if r.get("evaluation"))
    accepted = sum(
        1
        for r in experiments
        if (r.get("evaluation") or {}).get("decision", {}).get("decision") == "accepted"
    )
    domains = sorted({r["metadata"]["domain"] for r in experiments})
    difficulties = sorted({r["metadata"]["difficulty"] for r in experiments})
    quality = {
        "sft": _read_counts(staging, "sft/sft.manifest.json"),
        "policy": _read_counts(staging, "policy/policy.manifest.json"),
        "eval": _read_counts(staging, "eval/eval.manifest.json"),
    }
    lines = [
        f"# RSRC release quality report (rsrc-v{manifest['release']['version']})",
        "",
        "## Coverage",
        "",
        f"- Registered seed families: {manifest['seed_count']}",
        f"- Domains: {len(domains)} ({', '.join(domains)})",
        f"- Difficulty levels: {', '.join(difficulties)}",
        f"- Experiments generated: {total}; with trajectories: {with_trajectory}; "
        f"evaluated: {evaluated}; accepted: {accepted}",
        f"- Split counts: {json.dumps(manifest['splits']['counts'])}",
        "",
        "## Corpus metrics",
        "",
    ]
    for target in ("sft", "policy", "eval"):
        payload = quality[target]
        if not payload:
            continue
        lines.append(f"- **{target}**: {json.dumps(payload, sort_keys=True)}")
    lines.extend(
        [
            "",
            "## Gates",
            "",
            f"- Leakage incidents: {len(manifest['leakage_audit']['incidents'])} "
            f"(clean={manifest['leakage_audit']['clean']})",
            f"- Duplicate families: {len(manifest['duplicate_families'])}",
            f"- Files hashed in MANIFEST.json: {len(manifest['file_hashes'])}",
            "",
            "Hard-fail conditions: any leakage incident, any unverified accepted record, "
            "any duplicate rate above 2%. See MANIFEST.json for machine-readable values.",
            "",
        ]
    )
    return "\n".join(lines)


def _data_card(version: str, split_map: dict[str, str], seeds: list) -> str:
    domains: dict[str, int] = {}
    for seed in seeds:
        domains[seed.domain] = domains.get(seed.domain, 0) + 1
    lines = [
        f"# RSRC data card (rsrc-v{version})",
        "",
        "## Provenance",
        "",
        "- Fully synthetic corpus generated by the RSRC generator from versioned",
        "  equation-family seeds (`data/seeds`). No human or licensed data is included.",
        "- Every experiment was executed through Rosolver 0.2.0 (`rosolver.mcp.tools`)",
        "  and recorded as replayable tool-call trajectories.",
        "- Ground truth is produced by an independent engine (SymPy analytic",
        "  evaluation, tightly toleranced SciPy ODE solves, or an independent",
        "  finite-difference PDE reference) and stored only under `data/evaluation/`.",
        "",
        "## Composition",
        "",
        f"- {len(seeds)} equation families across {len(domains)} domains: "
        + ", ".join(f"{k} ({v})" for k, v in sorted(domains.items())),
        "- Tasks: problem interpretation, mathematical formulation, tool selection,",
        "  result interpretation, failure diagnosis, scientific reporting, and",
        "  policy transitions with a versioned reward (reward-1.0.0).",
        f"- Splits: {json.dumps(_split_counts(split_map))} by family lineage; the",
        "  `eval` partition (RSRC-EVAL) is excluded from every training export.",
        "",
        "## Intended use",
        "",
        "- Training and benchmarking scientific reasoning models that operate",
        "  computational tools (formulation, calibration, simulation, verification).",
        "- The policy corpus supports action-selection research under explicit budgets.",
        "",
        "## Limitations",
        "",
        "- Synthetic observations carry configured noise models; real experimental",
        "  systematics (drift, calibration error, human reading error) are absent.",
        "- Parameter identifiability varies by family; some calibrations are",
        "  deliberately non-identifiable and are labelled as such in the evaluation.",
        "- Chaotic and stiff families are sampled on short horizons; extrapolation",
        "  claims beyond the recorded regimes are unsupported.",
        "",
        "## Licensing",
        "",
        "- Proprietary research dataset (see pyproject.toml). Redistribution of",
        "  generated corpora follows the repository licence.",
        "",
    ]
    return "\n".join(lines)
