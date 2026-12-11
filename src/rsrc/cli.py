"""Command-line interface for RSRC."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from rsrc import GENERATOR_VERSION, __version__
from rsrc.datasets.builder import CorpusBuildError, build_corpus
from rsrc.datasets.release import ReleaseError, export_release
from rsrc.evaluation.evaluator import evaluate_batch
from rsrc.execution.runner import TrajectoryError, replay_experiment, run_batch
from rsrc.generators.factory import generate_batch
from rsrc.generators.scenarios import ScenarioError, matrix_overrides
from rsrc.llm.ollama_client import (
    DEFAULT_MODEL,
    OllamaConfigError,
    OllamaRequestError,
)
from rsrc.llm.ollama_client import (
    chat as ollama_chat,
)
from rsrc.quality.capability_matrix import (
    _capability_matrix_markdown,
    build_capability_matrix,
)
from rsrc.registry.loader import SeedError, SeedRegistry, seed_fingerprint
from rsrc.schemas.models import export_json_schemas
from rsrc.storage.io import read_jsonl


def _data_root(args: argparse.Namespace) -> Path:
    return Path(getattr(args, "data_root", "data"))


def _seeds_root(args: argparse.Namespace) -> Path:
    return Path(getattr(args, "seeds_root", "data/seeds"))


def _print(payload: Any, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    elif isinstance(payload, list):
        for item in payload:
            print(item if isinstance(item, str) else json.dumps(item, sort_keys=True))
    elif isinstance(payload, dict):
        for key, value in payload.items():
            print(f"{key}: {value}")
    else:
        print(payload)


def cmd_seeds(args: argparse.Namespace) -> int:
    registry = SeedRegistry(_seeds_root(args))
    try:
        if args.seeds_command == "list":
            seeds = registry.load_all()
            rows = [
                {
                    "seed_id": seed.seed_id,
                    "version": seed.version,
                    "domain": seed.domain,
                    "problem_classes": seed.problem_classes,
                    "system": seed.system.type,
                    "fingerprint": seed_fingerprint(seed),
                }
                for seed in seeds
            ]
            _print(rows if args.json else [f"{r['seed_id']}  {r['domain']}  {r['system']}" for r in rows], args.json)
            return 0
        if args.seeds_command == "show":
            seed = registry.load(args.seed_id)
            _print(seed.model_dump(mode="json"), args.json)
            return 0
        if args.seeds_command == "validate":
            targets = registry.load_all() if args.all else [registry.load(args.seed_id)]
            results = [
                {"seed_id": seed.seed_id, "valid": True, "fingerprint": seed_fingerprint(seed)}
                for seed in targets
            ]
            _print(results if args.json else [f"{r['seed_id']}: valid" for r in results], args.json)
            return 0
    except SeedError as exc:
        payload = {"valid": False, "error": str(exc)}
        _print(payload, args.json)
        return 1
    return 2


def cmd_generate(args: argparse.Namespace) -> int:
    registry = SeedRegistry(_seeds_root(args))
    try:
        seeds = registry.load_all() if args.all else [registry.load(args.seed)]
    except SeedError as exc:
        _print({"ok": False, "error": str(exc)}, args.json)
        return 1

    overrides: dict[str, Any] = {}
    if args.noise is not None:
        overrides["noise_level"] = args.noise
    if args.missing is not None:
        overrides["missing_rate"] = args.missing
    if args.outliers is not None:
        overrides["outlier_rate"] = args.outliers
    if args.samples is not None:
        overrides["sample_count"] = args.samples
    if args.scenario:
        overrides["scenario"] = args.scenario

    try:
        scenario_sets: list[dict[str, Any] | None] = [None]
        if args.matrix:
            scenario_sets = list(matrix_overrides(args.matrix, args.generation_config))
        elif args.scenario:
            scenario_sets = [{"scenario": args.scenario}]
        if overrides:
            scenario_sets = [{**(scenario or {}), **overrides} for scenario in scenario_sets]
        results = []
        for scenario_overrides in scenario_sets:
            results.extend(
                generate_batch(
                    seeds,
                    _data_root(args),
                    count_per_seed=args.count,
                    global_seed=args.random_seed,
                    generation_overrides=scenario_overrides or None,
                )
            )
    except ScenarioError as exc:
        _print({"ok": False, "error": str(exc)}, args.json)
        return 1
    except Exception as exc:
        _print({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, args.json)
        return 1

    payload = {
        "ok": True,
        "generator_version": GENERATOR_VERSION,
        "count": len(results),
        "experiments": [
            {
                "experiment_id": item.record.experiment_id,
                "seed_id": item.record.seed_id,
                "difficulty": item.record.metadata.difficulty,
                "observations_ref": item.record.problem.observations_ref,
                "ground_truth_ref": item.record.ground_truth_ref,
            }
            for item in results
        ],
    }
    if args.json:
        _print(payload, True)
    else:
        print(f"generated {len(results)} experiments")
        for item in results:
            print(
                f"{item.record.experiment_id}  {item.record.seed_id:<28} "
                f"{item.record.metadata.difficulty}  {item.record.problem.observations_ref}"
            )
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    try:
        if args.replay:
            outcome = replay_experiment(args.replay, _data_root(args), _seeds_root(args))
            _print(outcome, args.json)
            if not args.json:
                verdict = "match" if outcome["match"] else "MISMATCH"
                print(
                    f"replay {outcome['experiment_id']}: {verdict} "
                    f"({outcome['events_compared']} events compared)"
                )
            return 0 if outcome["match"] else 1
        results = run_batch(
            _data_root(args),
            _seeds_root(args),
            experiment_ids=args.experiment or None,
            limit=args.limit,
            input_path=args.input,
        )
    except TrajectoryError as exc:
        _print({"ok": False, "error": str(exc)}, args.json)
        return 1
    except Exception as exc:
        _print({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, args.json)
        return 1

    trajectory_rows: list[dict[str, Any]] = [
        {
            "experiment_id": result.experiment_id,
            "seed_id": result.seed_id,
            "trajectory_ref": result.trajectory_ref,
            "actions": result.actions,
            "failed": result.failed,
        }
        for result in results
    ]
    payload = {
        "ok": True,
        "experiments": len(results),
        "actions": sum(result.actions for result in results),
        "failed": sum(result.failed for result in results),
        "trajectories": trajectory_rows,
    }
    if args.json:
        _print(payload, True)
    else:
        print(f"recorded {payload['actions']} Rosolver actions across {payload['experiments']} experiments")
        for item in trajectory_rows:
            print(
                f"{item['experiment_id']}  {item['seed_id']:<26} "
                f"{item['actions']} actions  {item['failed']} failed  {item['trajectory_ref']}"
            )
    return 0 if payload["failed"] == 0 else 1


def cmd_dataset(args: argparse.Namespace) -> int:
    try:
        results = build_corpus(
            _data_root(args),
            args.target,
            args.out,
            dataset_version=args.version,
            seeds_root=_seeds_root(args),
            split=args.split,
        )
    except CorpusBuildError as exc:
        _print({"ok": False, "error": str(exc)}, args.json)
        return 1
    except Exception as exc:
        _print({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, args.json)
        return 1
    dataset_rows: list[dict[str, Any]] = [
        {
            "target": result.target,
            "path": str(result.path),
            "manifest": str(result.manifest_path),
            "count": result.count,
            "split": result.split,
        }
        for result in results
    ]
    payload = {"ok": True, "datasets": dataset_rows}
    if args.json:
        _print(payload, True)
    else:
        for item in dataset_rows:
            print(f"{item['target']}: {item['count']} records -> {item['path']}")
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    records = read_jsonl(_data_root(args) / "raw" / "experiments.jsonl")
    by_domain: dict[str, int] = {}
    by_seed: dict[str, int] = {}
    by_difficulty: dict[str, int] = {}
    with_trajectory = 0
    actions = 0
    for record in records:
        by_domain[record["metadata"]["domain"]] = by_domain.get(record["metadata"]["domain"], 0) + 1
        by_seed[record["seed_id"]] = by_seed.get(record["seed_id"], 0) + 1
        by_difficulty[record["metadata"]["difficulty"]] = (
            by_difficulty.get(record["metadata"]["difficulty"], 0) + 1
        )
        trajectory = record.get("trajectory") or []
        if trajectory:
            with_trajectory += 1
            actions += len(trajectory)
    payload = {
        "experiments": len(records),
        "seeds": len(by_seed),
        "domains": sorted(by_domain),
        "by_domain": dict(sorted(by_domain.items())),
        "by_seed": dict(sorted(by_seed.items())),
        "by_difficulty": dict(sorted(by_difficulty.items())),
        "experiments_with_trajectory": with_trajectory,
        "rosolver_actions": actions,
    }
    _print(payload, args.json)
    return 0


def cmd_schemas(args: argparse.Namespace) -> int:
    written = export_json_schemas(args.out)
    _print({"ok": True, "written": written}, args.json)
    return 0


def _contains_ground_truth(value: Any) -> bool:
    if isinstance(value, dict):
        if value.get("ground_truth") or value.get("true_parameters"):
            return True
        if value.get("true_value") not in (None, ""):
            return True
        return any(_contains_ground_truth(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_ground_truth(item) for item in value)
    return False


def cmd_quality(args: argparse.Namespace) -> int:
    root = Path(args.dataset)
    if (root / "MANIFEST.json").exists():
        return _quality_release(root, args)
    raw = root / "raw" / "experiments.jsonl" if (root / "raw").exists() else root / "experiments.jsonl"
    records = read_jsonl(raw)
    issues: list[str] = []
    seen: set[str] = set()
    for record in records:
        experiment = record.get("experiment_id")
        if not experiment:
            issues.append("record missing experiment_id")
            continue
        if experiment in seen:
            issues.append(f"duplicate experiment_id: {experiment}")
        seen.add(experiment)
        public_path = root / "public" / "problems" / f"{experiment}.json"
        if public_path.exists():
            try:
                public_payload = json.loads(public_path.read_text())
            except json.JSONDecodeError as exc:
                issues.append(f"invalid public problem JSON {public_path}: {exc}")
                continue
            if _contains_ground_truth(public_payload):
                issues.append(f"public problem may contain ground truth: {public_path}")
        else:
            issues.append(f"missing public problem: {public_path}")
        observations = root / record.get("problem", {}).get("observations_ref", "")
        if not observations.exists():
            issues.append(f"missing observations: {observations}")
        trajectory = record.get("trajectory") or []
        if getattr(args, "require_trajectories", False) and not trajectory:
            issues.append(f"missing trajectory: {experiment}")
        for event in trajectory:
            ref = str(event.get("result_ref", "")).split("#")[0]
            if not ref:
                issues.append(f"trajectory event missing result_ref: {experiment}")
                continue
            path = root / ref
            if not path.exists():
                issues.append(f"missing trajectory file: {path}")
            else:
                text = path.read_text()
                if "true_parameters" in text or "evaluation/" in text:
                    issues.append(f"trajectory may contain ground truth: {path}")
    payload = {
        "ok": not issues,
        "experiments": len(records),
        "unique_experiments": len(seen),
        "issues": issues,
    }
    _print(payload, args.json)
    return 0 if not issues else 1


def cmd_capability_matrix(args: argparse.Namespace) -> int:
    try:
        payload = build_capability_matrix(_seeds_root(args))
    except Exception as exc:
        _print({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, args.json)
        return 1
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(_capability_matrix_markdown(payload) + "\n", encoding="utf-8")
        payload["written_to"] = str(out_path)
    _print(payload, args.json)
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    try:
        payload = evaluate_batch(
            _data_root(args),
            experiment_ids=args.experiment or None,
            limit=args.limit,
        )
    except Exception as exc:
        _print({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, args.json)
        return 1
    if args.json:
        _print(payload, True)
    else:
        print(
            f"evaluated {payload['evaluated']} experiments "
            f"({payload['unevaluated']} without trajectories)"
        )
        for decision, count in payload["decisions"].items():
            print(f"  {decision}: {count}")
        if payload["mean_calibration_r2"] is not None:
            print(f"  mean calibration R^2: {payload['mean_calibration_r2']}")
    return 0


def _quality_release(root: Path, args: argparse.Namespace) -> int:
    """Quality gate for an exported release: hashes, schemas, and leakage."""
    import hashlib

    from rsrc.schemas.models import PolicyTransition, SFTRecord
    from rsrc.training.baselines import normalize_action

    issues: list[str] = []
    manifest = json.loads((root / "MANIFEST.json").read_text())

    for relative, recorded in manifest.get("file_hashes", {}).items():
        path = root / relative
        if not path.exists():
            issues.append(f"missing release file: {relative}")
            continue
        digest = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != recorded:
            issues.append(f"hash mismatch: {relative}")

    counts: dict[str, int] = {}
    for name, model in (
        ("sft/sft.jsonl", SFTRecord),
        ("policy/policy.jsonl", PolicyTransition),
    ):
        path = root / name
        if not path.exists():
            issues.append(f"missing export: {name}")
            continue
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        counts[name] = len(rows)
        for row in rows:
            try:
                model.model_validate(row)
            except Exception as exc:
                issues.append(f"{name}: invalid record: {exc}")
                break
        if name.endswith("sft.jsonl"):
            for row in rows:
                call = next(
                    (
                        message["content"]
                        for message in row["messages"]
                        if message["role"] == "assistant" and message["content"].startswith("{")
                    ),
                    None,
                )
                if call is None:
                    continue
                try:
                    payload = json.loads(call)
                except json.JSONDecodeError:
                    issues.append(f"{name}: unparseable tool call in {row['sample_id']}")
                    continue
                tool = str(payload.get("tool", ""))
                action = str(payload.get("action", tool))
                if normalize_action(action) not in {"capabilities", "dimensional_analysis",
                                                    "formulation", "validate_model", "calibration",
                                                    "rank_candidates", "simulation", "verification",
                                                    "scale_audit", "claim_audit",
                                                    "screen_candidates", "validate_results",
                                                    "report", "project", "import_external"}:
                    issues.append(f"{name}: unknown tool action {action!r}")
                    break

    leakage = manifest.get("leakage_audit", {})
    if not leakage.get("clean", False):
        issues.append(f"leakage audit failed: {leakage.get('incidents')}")
    duplicates = manifest.get("duplicate_families", {})
    total_families = sum(manifest.get("splits", {}).get("counts", {}).values()) or 1
    if len(duplicates) / total_families > 0.02:
        issues.append(f"duplicate family rate above 2%: {len(duplicates)}/{total_families}")

    payload = {
        "ok": not issues,
        "release": str(root),
        "release_version": manifest.get("release", {}).get("version"),
        "counts": counts,
        "leakage_clean": leakage.get("clean", False),
        "duplicate_families": len(duplicates),
        "issues": issues,
    }
    _print(payload, args.json)
    return 0 if not issues else 1


def cmd_export(args: argparse.Namespace) -> int:
    try:
        payload = export_release(_data_root(args), args.version, _seeds_root(args))
    except ReleaseError as exc:
        _print({"ok": False, "error": str(exc)}, args.json)
        return 1
    except Exception as exc:
        _print({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, args.json)
        return 1
    if args.json:
        _print(payload, True)
    else:
        print(f"release written to {payload['release']}")
        for item in payload["exports"]:
            print(f"  {item['target']}: {item['count']} records -> {item['file']}")
        print(f"  leakage clean: {payload['leakage']['clean']}")
        print(f"  duplicate families: {payload['duplicate_families']}")
        print(f"  hashed files: {payload['files']}")
    return 0


def cmd_llm(args: argparse.Namespace) -> int:
    try:
        reply = ollama_chat(args.prompt, model=args.model, system=args.system)
    except OllamaConfigError as exc:
        _print({"ok": False, "error": str(exc)}, args.json)
        return 2
    except OllamaRequestError as exc:
        _print({"ok": False, "error": str(exc)}, args.json)
        return 1

    if args.json:
        _print({"ok": True, "model": args.model, "reply": reply}, True)
    else:
        print(reply)
    return 0


def cmd_solvers(args: argparse.Namespace) -> int:
    """Inspect, probe, install and dispatch the solver backends Rosolver recommends."""
    from rsrc.adapters.solvers import SOLVER_BACKENDS, install, probe_all, select_solver

    if args.solvers_command == "list":
        rows = [
            {
                "solver": name,
                "kind": backend.kind,
                "packages": list(backend.packages),
                "license": backend.license,
                "note": backend.note,
            }
            for name, backend in sorted(SOLVER_BACKENDS.items())
        ]
        _print(rows if args.json else [f"{r['solver']:10s} {r['kind']:16s} {', '.join(r['packages']) or '(builtin)'}" for r in rows], args.json)
        return 0

    if args.solvers_command == "probe":
        availability = probe_all()
        _print(availability, args.json)
        return 0

    if args.solvers_command == "install":
        payload = install(args.solver, run=args.yes)
        _print(payload, args.json)
        if not args.json:
            command = payload["command"]
            assert isinstance(command, list)
            print(" ".join(str(part) for part in command))
        code = payload.get("returncode")
        return 0 if code in (None, 0) else int(str(code))

    if args.solvers_command == "select":
        from rosolver.problem_structure import analyze_problem

        analysis = analyze_problem(args.problem)
        decision = select_solver(analysis, prefer=args.prefer or ())
        payload = decision.as_dict()
        payload["classification"] = analysis.classification.model_dump(mode="json")
        _print(payload, args.json)
        return 0 if decision.status in {"dispatch", "dispatch_conditional"} else 1

    return 2


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    parser.add_argument("--data-root", default=argparse.SUPPRESS)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rsrc", description="Rosolver Scientific Reasoning Corpus")
    parser.add_argument("--version", action="version", version=f"rsrc {__version__}")
    parser.add_argument("--data-root", default="data", help="data root (default: data)")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    sub = parser.add_subparsers(dest="command", required=True)

    seeds = sub.add_parser("seeds", help="inspect and validate seeds")
    seeds_sub = seeds.add_subparsers(dest="seeds_command", required=True)
    seeds_list = seeds_sub.add_parser("list")
    seeds_list.add_argument("--seeds-root", default="data/seeds")
    _add_common(seeds_list)
    seeds_list.set_defaults(func=cmd_seeds)
    seeds_show = seeds_sub.add_parser("show")
    seeds_show.add_argument("seed_id")
    seeds_show.add_argument("--seeds-root", default="data/seeds")
    _add_common(seeds_show)
    seeds_show.set_defaults(func=cmd_seeds)
    seeds_validate = seeds_sub.add_parser("validate")
    seeds_validate.add_argument("seed_id", nargs="?")
    seeds_validate.add_argument("--all", action="store_true")
    seeds_validate.add_argument("--seeds-root", default="data/seeds")
    _add_common(seeds_validate)
    seeds_validate.set_defaults(func=cmd_seeds)

    generate = sub.add_parser("generate", help="generate synthetic experiments")
    generate.add_argument("--seed")
    generate.add_argument("--all", action="store_true")
    generate.add_argument("--count", type=int, default=1)
    generate.add_argument("--random-seed", type=int, default=42)
    generate.add_argument("--noise", type=float)
    generate.add_argument("--missing", type=float)
    generate.add_argument("--outliers", type=float)
    generate.add_argument("--samples", type=int)
    generate.add_argument("--scenario")
    generate.add_argument("--matrix")
    generate.add_argument("--generation-config", default="configs/generation.yaml")
    generate.add_argument("--seeds-root", default="data/seeds")
    _add_common(generate)
    generate.set_defaults(func=cmd_generate)

    run = sub.add_parser("run", help="execute experiments through Rosolver and record trajectories")
    run.add_argument("--input", default=None)
    run.add_argument("--experiment", action="append")
    run.add_argument("--limit", type=int)
    run.add_argument("--replay")
    run.add_argument("--backend", default="rosolver")
    run.add_argument("--seeds-root", default="data/seeds")
    _add_common(run)
    run.set_defaults(func=cmd_run)

    capability = sub.add_parser("capability-matrix", help="report seed domain x tool coverage")
    capability.add_argument("--out")
    capability.add_argument("--seeds-root", default="data/seeds")
    _add_common(capability)
    capability.set_defaults(func=cmd_capability_matrix)

    evaluate = sub.add_parser("evaluate", help="score recorded experiments against ground truth")
    evaluate.add_argument("--experiment", action="append")
    evaluate.add_argument("--limit", type=int)
    _add_common(evaluate)
    evaluate.set_defaults(func=cmd_evaluate)

    dataset = sub.add_parser("dataset", help="build training datasets from trajectories")
    dataset_sub = dataset.add_subparsers(dest="dataset_command", required=True)
    build = dataset_sub.add_parser("build")
    build.add_argument("--target", choices=["sft", "policy", "eval", "all"], default="all")
    build.add_argument("--out")
    build.add_argument("--version", default="0.1.0")
    build.add_argument("--split", choices=["train", "validation", "test"])
    build.add_argument("--seeds-root", default="data/seeds")
    _add_common(build)
    build.set_defaults(func=cmd_dataset)

    stats = sub.add_parser("stats", help="dataset statistics")
    _add_common(stats)
    stats.set_defaults(func=cmd_stats)

    schemas = sub.add_parser("schemas", help="export JSON Schemas")
    schemas_sub = schemas.add_subparsers(dest="schemas_command", required=True)
    export = schemas_sub.add_parser("export")
    export.add_argument("--out", default="schemas")
    _add_common(export)
    export.set_defaults(func=cmd_schemas)

    release = sub.add_parser("export", help="export an immutable dataset release")
    release.add_argument("--version", required=True)
    release.add_argument("--seeds-root", default="data/seeds")
    _add_common(release)
    release.set_defaults(func=cmd_export)

    quality = sub.add_parser("quality", help="run dataset quality checks")
    quality.add_argument("--dataset", default="data")
    quality.add_argument("--require-trajectories", action="store_true")
    _add_common(quality)
    quality.set_defaults(func=cmd_quality)

    llm = sub.add_parser("llm", help="call open models through Ollama Cloud")
    llm_sub = llm.add_subparsers(dest="llm_command", required=True)
    chat = llm_sub.add_parser("chat", help="send a chat request to Ollama Cloud")
    chat.add_argument("--prompt", required=True)
    chat.add_argument("--model", default=DEFAULT_MODEL)
    chat.add_argument("--system")
    _add_common(chat)
    chat.set_defaults(func=cmd_llm)

    solvers = sub.add_parser(
        "solvers", help="inspect, probe, install and dispatch Rosolver-recommended solver backends"
    )
    solvers_sub = solvers.add_subparsers(dest="solvers_command", required=True)
    solvers_list = solvers_sub.add_parser("list", help="list known solver backends and install packages")
    _add_common(solvers_list)
    solvers_list.set_defaults(func=cmd_solvers)
    solvers_probe = solvers_sub.add_parser("probe", help="report which backends are installed")
    _add_common(solvers_probe)
    solvers_probe.set_defaults(func=cmd_solvers)
    solvers_install = solvers_sub.add_parser("install", help="print (or run with --yes) the pip install")
    solvers_install.add_argument("solver", nargs="+", help="solver names, e.g. HiGHS SCIP")
    solvers_install.add_argument("--yes", action="store_true", help="actually run the install")
    _add_common(solvers_install)
    solvers_install.set_defaults(func=cmd_solvers)
    solvers_select = solvers_sub.add_parser(
        "select", help="classify a problem file and choose the solver to dispatch"
    )
    solvers_select.add_argument("problem", help="ProblemInput YAML or JSON file")
    solvers_select.add_argument("--prefer", action="append", help="preferred solver name")
    _add_common(solvers_select)
    solvers_select.set_defaults(func=cmd_solvers)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "seeds" and args.seeds_command == "validate":
        if not args.all and not args.seed_id:
            parser.error("seeds validate requires a seed_id or --all")
    if args.command == "generate":
        if not args.all and not args.seed:
            parser.error("generate requires --seed or --all")
        if args.matrix and args.scenario:
            parser.error("generate accepts either --matrix or --scenario, not both")
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
