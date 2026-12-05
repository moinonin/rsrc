"""Scientific problem factory: seed -> synthetic experiment."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from rsrc import GENERATOR_VERSION
from rsrc.expression import ExpressionError, parse_expression
from rsrc.generators.rng import derive_rng, experiment_id
from rsrc.generators.sampling import sample_parameters
from rsrc.ground_truth.engine import Reference, generate_reference
from rsrc.observations.generator import ObservationResult, generate_observations
from rsrc.registry.loader import (
    SeedError,
    config_hash,
    constraint_violations,
    seed_fingerprint,
)
from rsrc.schemas.models import (
    ExperimentMetadata,
    ExperimentRecord,
    GenerationSpec,
    ObservationRecord,
    ProblemView,
    ProvenanceSpec,
    SeedSpec,
)
from rsrc.storage.io import created_at, index_experiment, upsert_jsonl, write_json


class GenerationError(RuntimeError):
    pass


@dataclass
class GeneratedExperiment:
    record: ExperimentRecord
    observation: ObservationRecord
    public_problem_path: Path
    observation_path: Path
    ground_truth_path: Path
    reference_path: Path


def build_generation_config(
    seed: SeedSpec,
    generation: GenerationSpec,
    global_seed: int,
) -> dict[str, Any]:
    return {
        "generator_version": GENERATOR_VERSION,
        "seed_id": seed.seed_id,
        "seed_version": seed.version,
        "seed_fingerprint": seed_fingerprint(seed),
        "random_seed": global_seed,
        "generation": generation.model_dump(mode="json"),
    }


def generate_experiment(
    seed: SeedSpec,
    index: int,
    data_root: Path | str,
    *,
    global_seed: int = 42,
    generation_overrides: dict[str, Any] | None = None,
) -> GeneratedExperiment:
    root = Path(data_root)
    overrides = generation_overrides or {}
    generation = GenerationSpec.model_validate(
        {**seed.generation.model_dump(mode="json"), **overrides}
    )
    config = build_generation_config(seed, generation, global_seed)
    config_digest = config_hash(config)
    rng = derive_rng(global_seed, seed.seed_id, config_digest, index)
    experiment = experiment_id(seed.seed_id, config_digest, index)

    parameters = _sample_valid_parameters(seed, rng)
    reference = generate_reference(seed, parameters, rng, generation.sample_count)
    observations = generate_observations(reference, generation, rng)

    observation_path = root / "public" / "observations" / f"{experiment}.parquet"
    checksum = observations.write_parquet(observation_path)

    reference_dir = root / "evaluation" / "reference_solutions"
    reference_dir.mkdir(parents=True, exist_ok=True)
    reference_path = reference_dir / f"{experiment}.parquet"
    _write_reference(reference, reference_path)

    observation_record = ObservationRecord(
        observation_id=f"obs-{experiment}",
        experiment_id=experiment,
        columns=observations.columns,
        units=observations.units,
        row_count=len(observations.rows),
        path=str(observation_path.relative_to(root)),
        checksum=checksum,
        sampling={
            "sample_count": generation.sample_count,
            "scenario": generation.scenario,
            "seed": seed.seed_id,
        },
        noise=observations.noise,
    )
    observation_meta_path = root / "public" / "observations" / f"{experiment}.json"
    write_json(observation_meta_path, observation_record.model_dump(mode="json"))

    problem = _public_problem(seed, generation, observation_record.path)
    public_problem_path = root / "public" / "problems" / f"{experiment}.json"
    write_json(public_problem_path, {"schema_version": "1.0.0", **problem.model_dump(mode="json")})

    ground_truth = {
        "schema_version": "1.0.0",
        "experiment_id": experiment,
        "seed_id": seed.seed_id,
        "seed_version": seed.version,
        "seed_fingerprint": seed_fingerprint(seed),
        "equation": reference.equation,
        "method": reference.method,
        "true_parameters": parameters,
        "reference_columns": reference.columns,
        "reference_checksum": reference.checksum(),
        "reference_path": str(reference_path.relative_to(root)),
        "noise": observations.noise,
        "diagnostics": reference.diagnostics,
        "created_at": created_at(),
    }
    ground_truth_path = root / "evaluation" / "ground_truth" / f"{experiment}.json"
    write_json(ground_truth_path, ground_truth)

    record = ExperimentRecord(
        experiment_id=experiment,
        seed_id=seed.seed_id,
        metadata=ExperimentMetadata(
            domain=seed.domain,
            problem_classes=seed.problem_classes,
            difficulty=_difficulty(seed, generation),
            generator_version=GENERATOR_VERSION,
            random_seed=global_seed,
            scenario=generation.scenario,
        ),
        problem=problem,
        ground_truth_ref=str(ground_truth_path.relative_to(root)),
        provenance=ProvenanceSpec(
            seed_id=seed.seed_id,
            generator_version=GENERATOR_VERSION,
            generator_hash=seed_fingerprint(seed),
            config_hash=config_digest,
            created_at=created_at(),
        ),
    )
    raw_path = root / "raw" / "experiments.jsonl"
    upsert_jsonl(raw_path, record.model_dump(mode="json"), key="experiment_id")
    index_experiment(root / "raw" / "rsrc.sqlite", record.model_dump(mode="json"))

    return GeneratedExperiment(
        record=record,
        observation=observation_record,
        public_problem_path=public_problem_path,
        observation_path=observation_path,
        ground_truth_path=ground_truth_path,
        reference_path=reference_path,
    )


def generate_batch(
    seeds: list[SeedSpec],
    data_root: Path | str,
    *,
    count_per_seed: int = 1,
    global_seed: int = 42,
    generation_overrides: dict[str, Any] | None = None,
) -> list[GeneratedExperiment]:
    results: list[GeneratedExperiment] = []
    for seed in seeds:
        for index in range(count_per_seed):
            results.append(
                generate_experiment(
                    seed,
                    index,
                    data_root,
                    global_seed=global_seed,
                    generation_overrides=generation_overrides,
                )
            )
    return results


def _sample_valid_parameters(seed: SeedSpec, rng: np.random.Generator) -> dict[str, float]:
    last_error = "no valid parameter sample"
    for _ in range(200):
        parameters = sample_parameters(seed, rng)
        violations = constraint_violations(seed, parameters)
        if not violations:
            return parameters
        last_error = f"constraints violated: {violations}"
    raise GenerationError(f"could not sample valid parameters for {seed.seed_id}: {last_error}")


def _public_problem(
    seed: SeedSpec,
    generation: GenerationSpec,
    observations_ref: str,
) -> ProblemView:
    variables: list[dict[str, Any]] = []
    for variable in seed.variables:
        if variable.role == "parameter":
            parameter = seed.parameters.get(variable.name)
            variables.append(
                {
                    "name": variable.name,
                    "symbol": variable.sym,
                    "role": variable.role,
                    "unit": variable.unit,
                    "description": variable.description or parameter.description if parameter else "",
                    "bounds": {
                        "lower": parameter.lower_bound if parameter else None,
                        "upper": parameter.upper_bound if parameter else None,
                    },
                }
            )
            continue
        variables.append(
            {
                "name": variable.name,
                "symbol": variable.sym,
                "role": variable.role,
                "unit": variable.unit,
                "description": variable.description,
                "domain": variable.domain.model_dump(mode="json") if variable.domain else None,
            }
        )

    description = seed.description or (
        f"Identify the mathematical relationship governing {seed.system.dependent or 'the system'} "
        f"from observations in {seed.domain}."
    )
    assumptions = list(seed.validity.get("assumptions", [])) if isinstance(seed.validity, dict) else []
    return ProblemView(
        description=description,
        variables=variables,
        observations_ref=observations_ref,
        known_assumptions=assumptions,
        constraints=list(seed.constraints),
        available_tools=list(seed.rosolver.expected_tools),
    )


def _difficulty(seed: SeedSpec, generation: GenerationSpec) -> str:
    inputs = sum(1 for v in seed.variables if v.role == "independent")
    parameters = len(seed.parameters)
    complexity = 0
    try:
        if seed.system.type == "explicit" and seed.system.expression:
            expression = parse_expression(
                seed.system.expression, [v.sym for v in seed.variables]
            )
            complexity = int(__import__("sympy").count_ops(expression))
        else:
            complexity = sum(
                int(__import__("sympy").count_ops(parse_expression(rhs, [v.sym for v in seed.variables])))
                for rhs in seed.system.rhs.values()
            )
    except ExpressionError:
        complexity = 4
    score = (
        0.15 * inputs
        + 0.20 * parameters
        + 0.08 * complexity
        + 1.5 * generation.noise_level
        + 1.0 * generation.missing_rate
        + 1.0 * generation.outlier_rate
    )
    if score < 0.8:
        return "L1"
    if score < 1.4:
        return "L2"
    if score < 2.0:
        return "L3"
    if score < 2.6:
        return "L4"
    return "L5"


def _write_reference(reference: Reference, path: Path) -> None:
    table = pa.Table.from_pydict(
        {column: pa.array(reference.arrays[column]) for column in reference.columns}
    )
    pq.write_table(table, path)
