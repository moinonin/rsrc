"""Canonical Pydantic models for RSRC records.

The models are the runtime source of truth. JSON Schema files are generated from
them and checked in under ``schemas/``.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Role = Literal["independent", "dependent", "parameter", "latent", "control", "state", "derived"]
Ocean = Literal["uniform", "loguniform", "integer", "categorical"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class DomainSpec(StrictModel):
    minimum: float | None = None
    maximum: float | None = None
    minimum_inclusive: bool = True
    maximum_inclusive: bool = True

    @model_validator(mode="after")
    def _ordered(self) -> DomainSpec:
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError("domain minimum must not exceed maximum")
        return self

    def contains(self, value: float) -> bool:
        if self.minimum is not None:
            if self.minimum_inclusive and value < self.minimum:
                return False
            if not self.minimum_inclusive and value <= self.minimum:
                return False
        if self.maximum is not None:
            if self.maximum_inclusive and value > self.maximum:
                return False
            if not self.maximum_inclusive and value >= self.maximum:
                return False
        return True


class MeasurementSpec(StrictModel):
    uncertainty: float | None = None
    noise_model: str | None = None


class VariableSpec(StrictModel):
    name: str
    symbol: str | None = None
    role: Role
    unit: str = "1"
    description: str = ""
    domain: DomainSpec | None = None
    sampler: Ocean = "uniform"
    measurement: MeasurementSpec | None = None

    @field_validator("symbol")
    @classmethod
    def _symbol_fallback(cls, value: str | None, info: Any) -> str:
        return value or info.data["name"]

    @property
    def sym(self) -> str:
        return self.symbol or self.name


class ParameterSpec(StrictModel):
    unit: str = "1"
    description: str = ""
    true_value: float | None = None
    lower_bound: float | None = None
    upper_bound: float | None = None
    distribution: Ocean = "uniform"

    @model_validator(mode="after")
    def _bounds(self) -> ParameterSpec:
        if (
            self.lower_bound is not None
            and self.upper_bound is not None
            and self.lower_bound > self.upper_bound
        ):
            raise ValueError("parameter lower_bound must not exceed upper_bound")
        if self.true_value is not None:
            if self.lower_bound is not None and self.true_value < self.lower_bound:
                raise ValueError("true_value must be within parameter bounds")
            if self.upper_bound is not None and self.true_value > self.upper_bound:
                raise ValueError("true_value must be within parameter bounds")
        return self


BoundaryKind = Literal["dirichlet", "periodic", "outflow", "neumann"]


class SystemSpec(StrictModel):
    type: Literal["explicit", "ode", "pde"]
    expression: str | None = None
    dependent: str | None = None
    state: list[str] = Field(default_factory=list)
    rhs: dict[str, str] = Field(default_factory=dict)
    indep: str = "t"
    t_span: tuple[float, float] | None = None
    y0: dict[str, float] = Field(default_factory=dict)
    # PDE-only fields: a 1-D conservation balance
    #   d(field)/dt + d(flux)/dx = d(diffusivity * d(field)/dx)/dx + source
    # flux/diffusivity/source are strings for single-field laws and per-field
    # mappings for multi-field laws.
    time: str = "t"
    fields: list[str] = Field(default_factory=list)
    flux: str | dict[str, str] | None = None
    diffusivity: str | dict[str, str] | None = None
    source: str | dict[str, str] = "0"
    initial: dict[str, str] = Field(default_factory=dict)
    domain: tuple[float, float] | None = None
    bc: BoundaryKind = "dirichlet"

    @model_validator(mode="after")
    def _consistent(self) -> SystemSpec:
        if self.type == "explicit":
            if not self.expression:
                raise ValueError("explicit systems require an expression")
            if not self.dependent:
                raise ValueError("explicit systems require a dependent variable")
        elif self.type == "ode":
            if not self.state:
                raise ValueError("ode systems require state variables")
            if set(self.rhs) != set(self.state):
                raise ValueError("ode rhs keys must match state variables")
            if self.t_span is None or len(self.t_span) != 2:
                raise ValueError("ode systems require a t_span of length 2")
            if self.t_span[0] >= self.t_span[1]:
                raise ValueError("t_span must be increasing")
            missing = set(self.state) - set(self.y0)
            if missing:
                raise ValueError(f"ode y0 missing state variables: {sorted(missing)}")
        else:
            if not self.fields:
                raise ValueError("pde systems require fields")
            if set(self.initial) != set(self.fields):
                raise ValueError(
                    "pde initial conditions must have exactly one expression per field: "
                    f"fields={sorted(self.fields)} initial={sorted(self.initial)}"
                )
            if self.flux is None:
                raise ValueError("pde systems require a flux expression")
            if self.t_span is None or len(self.t_span) != 2:
                raise ValueError("pde systems require a t_span of length 2")
            if self.t_span[0] >= self.t_span[1]:
                raise ValueError("t_span must be increasing")
            if self.domain is None or len(self.domain) != 2:
                raise ValueError("pde systems require a spatial domain of length 2")
            if self.domain[0] >= self.domain[1]:
                raise ValueError("spatial domain must be increasing")
        return self


class GroundTruthSpec(StrictModel):
    kind: Literal["analytical", "numerical"]
    verification: list[str] = Field(default_factory=list)
    method: str | None = None
    rtol: float = 1e-10
    atol: float = 1e-12
    invariants: list[str] = Field(default_factory=list)
    notes: str = ""


class GenerationSpec(StrictModel):
    enabled: bool = True
    version: str = "1.0.0"
    sample_count: int = Field(default=200, ge=2)
    noise_model: Literal["none", "gaussian", "heteroscedastic"] = "gaussian"
    noise_level: float = Field(default=0.02, ge=0.0)
    relative_noise: bool = True
    missing_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    outlier_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    outlier_scale: float = Field(default=5.0, ge=1.0)
    sampler: Ocean = "uniform"
    scenario: str = "baseline"


class RosolverSpec(StrictModel):
    expected_tools: list[str] = Field(default_factory=list)
    action_plan: list[str] = Field(default_factory=list)
    model_template: str | None = None


class ProvenanceSpec(StrictModel):
    source_type: Literal["synthetic"] = "synthetic"
    seed_id: str
    generator_version: str = "1.0.0"
    generator_hash: str = ""
    config_hash: str = ""
    created_at: str = "1970-01-01T00:00:00Z"


class SeedSpec(StrictModel):
    seed_id: str
    version: str = "1.0.0"
    domain: str
    description: str = ""
    problem_classes: list[str] = Field(min_length=1)
    system: SystemSpec
    variables: list[VariableSpec] = Field(min_length=1)
    parameters: dict[str, ParameterSpec] = Field(default_factory=dict)
    constraints: list[str] = Field(default_factory=list)
    validity: dict[str, Any] = Field(default_factory=dict)
    ground_truth: GroundTruthSpec
    generation: GenerationSpec = Field(default_factory=GenerationSpec)
    rosolver: RosolverSpec = Field(default_factory=RosolverSpec)
    provenance: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _unique_and_consistent(self) -> SeedSpec:
        names = [v.name for v in self.variables]
        symbols = [v.sym for v in self.variables]
        if len(set(names)) != len(names):
            raise ValueError("variable names must be unique")
        if len(set(symbols)) != len(symbols):
            raise ValueError("variable symbols must be unique")
        unknown_params = set(self.parameters) - set(names)
        if unknown_params:
            raise ValueError(f"parameters not declared as variables: {sorted(unknown_params)}")
        declared = set(names)
        if self.system.type == "explicit" and self.system.expression:
            if self.system.dependent not in declared:
                raise ValueError("dependent variable must be declared")
        elif self.system.type == "ode":
            if set(self.system.state) - declared:
                raise ValueError("ode state variables must be declared")
            if self.system.indep not in declared:
                raise ValueError("ode independent variable must be declared")
        else:
            if set(self.system.fields) - declared:
                raise ValueError("pde fields must be declared")
            if self.system.indep not in declared:
                raise ValueError("pde spatial variable must be declared")
            if self.system.time not in declared:
                raise ValueError("pde time variable must be declared")
        return self

    def variable(self, name: str) -> VariableSpec:
        for variable in self.variables:
            if variable.name == name:
                return variable
        raise KeyError(name)


class ExperimentMetadata(StrictModel):
    domain: str
    problem_classes: list[str]
    difficulty: str
    generator_version: str
    random_seed: int
    scenario: str = "baseline"


class ProblemView(StrictModel):
    description: str
    variables: list[dict[str, Any]]
    observations_ref: str
    known_assumptions: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    available_tools: list[str] = Field(default_factory=list)


class ExperimentRecord(StrictModel):
    schema_version: str = "1.0.0"
    experiment_id: str
    seed_id: str
    metadata: ExperimentMetadata
    problem: ProblemView
    ground_truth_ref: str
    trajectory: list[dict[str, Any]] = Field(default_factory=list)
    evaluation: dict[str, Any] = Field(default_factory=dict)
    provenance: ProvenanceSpec


class ObservationRecord(StrictModel):
    schema_version: str = "1.0.0"
    observation_id: str
    experiment_id: str
    columns: list[str]
    units: dict[str, str]
    row_count: int
    path: str
    checksum: str
    sampling: dict[str, Any] = Field(default_factory=dict)
    noise: dict[str, Any] = Field(default_factory=dict)


class CandidateEquation(StrictModel):
    candidate_id: str
    expression: str
    canonical_expression: str = ""
    parameters: dict[str, dict[str, float | None]] = Field(default_factory=dict)
    properties: dict[str, Any] = Field(default_factory=dict)
    evaluation: dict[str, Any] = Field(default_factory=dict)
    status: Literal["candidate", "accepted", "rejected", "inconclusive"] = "candidate"


class EvaluationReport(StrictModel):
    evaluation_version: str = "1.0.0"
    equation_recovery: dict[str, Any] = Field(default_factory=dict)
    calibration: dict[str, float] = Field(default_factory=dict)
    physical_validation: dict[str, Any] = Field(default_factory=dict)
    generalization: dict[str, float] = Field(default_factory=dict)
    uncertainty: dict[str, Any] = Field(default_factory=dict)
    decision: dict[str, Any] = Field(default_factory=dict)


class SFTRecord(StrictModel):
    sample_id: str
    task_type: Literal[
        "problem_interpretation",
        "mathematical_formulation",
        "tool_selection",
        "result_interpretation",
        "failure_diagnosis",
        "scientific_reporting",
    ]
    messages: list[dict[str, str]]
    labels: dict[str, Any] = Field(default_factory=dict)
    provenance: dict[str, Any] = Field(default_factory=dict)


class PolicyTransition(StrictModel):
    transition_id: str
    state: dict[str, Any]
    action: dict[str, Any]
    next_state: dict[str, Any]
    outcome: dict[str, Any]
    reward: float
    terminal: bool = False
    reward_version: str = "reward-1.0.0"


class DatasetManifest(StrictModel):
    dataset: dict[str, Any]
    schema_version: str = "1.0.0"
    generator_version: str = "1.0.0"
    rosolver: dict[str, Any] = Field(default_factory=dict)
    seeds: dict[str, Any] = Field(default_factory=dict)
    splits: dict[str, str] = Field(default_factory=dict)
    provenance: dict[str, Any] = Field(default_factory=dict)
    quality: dict[str, Any] = Field(default_factory=dict)


SCHEMA_MODELS: dict[str, type[BaseModel]] = {
    "seed": SeedSpec,
    "experiment": ExperimentRecord,
    "observation": ObservationRecord,
    "candidate": CandidateEquation,
    "evaluation": EvaluationReport,
    "sft": SFTRecord,
    "policy": PolicyTransition,
    "manifest": DatasetManifest,
}


def export_json_schemas(directory: str | Any) -> list[str]:
    """Write one JSON Schema per canonical model. Returns written paths."""
    from pathlib import Path

    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    for name, model in SCHEMA_MODELS.items():
        path = out / f"{name}.schema.json"
        path.write_text(
            __import__("json").dumps(model.model_json_schema(), indent=2, sort_keys=True) + "\n"
        )
        written.append(str(path))
    return written
