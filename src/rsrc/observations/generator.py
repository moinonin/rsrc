"""Synthetic observation generation: noise, missingness, and outliers."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from rsrc.ground_truth.engine import Reference
from rsrc.schemas.models import GenerationSpec


class ObservationError(RuntimeError):
    pass


@dataclass
class ObservationResult:
    columns: list[str]
    units: dict[str, str]
    arrays: dict[str, np.ndarray]
    rows: list[dict[str, float | None]]
    checksum: str
    noise: dict[str, Any] = field(default_factory=dict)

    def write_parquet(self, path: Path) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        table = pa.Table.from_pydict({column: pa.array(self.arrays[column]) for column in self.columns})
        pq.write_table(table, path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        self.checksum = "sha256:" + digest
        return self.checksum


def generate_observations(
    reference: Reference,
    generation: GenerationSpec,
    rng: np.random.Generator,
) -> ObservationResult:
    """Apply the configured corruption model to a clean reference solution."""
    arrays = {column: np.array(reference.arrays[column], dtype=float, copy=True) for column in reference.columns}
    n = len(reference.arrays[reference.columns[0]])
    if n == 0:
        raise ObservationError("reference has no rows")

    if reference.clean_columns is not None:
        clean = set(reference.clean_columns)
    elif reference.method == "sympy_analytic":
        # The dependent value is the last column by construction.
        clean = set(reference.columns[:-1])
    elif reference.method.startswith("scipy"):
        # ODE references: only the leading independent column stays clean.
        clean = {reference.columns[0]}
    else:
        clean = {reference.columns[0]}
    target_columns = [c for c in reference.columns if c not in clean]

    noise_meta: dict[str, Any] = {
        "model": generation.noise_model,
        "level": generation.noise_level,
        "relative": generation.relative_noise,
        "missing_rate": generation.missing_rate,
        "outlier_rate": generation.outlier_rate,
        "outlier_scale": generation.outlier_scale,
        "target_columns": target_columns,
        "schema": "observation-noise-1.0.0",
    }

    for column in target_columns:
        values = arrays[column]
        if generation.noise_model != "none" and generation.noise_level > 0:
            if generation.relative_noise:
                sigma = generation.noise_level * np.maximum(np.abs(values), 1e-12)
            else:
                sigma = np.full(n, generation.noise_level)
            if generation.noise_model == "heteroscedastic":
                sigma = sigma * (1.0 + np.sqrt(np.abs(values)))
            values = values + rng.normal(0.0, sigma, size=n)

        if generation.outlier_rate > 0:
            count = int(round(generation.outlier_rate * n))
            if count:
                indices = rng.choice(n, size=count, replace=False)
                spread = float(np.nanstd(values)) or 1.0
                signs = rng.choice([-1.0, 1.0], size=count)
                values[indices] += signs * generation.outlier_scale * spread

        if generation.missing_rate > 0:
            values = values.astype(float)
            values[rng.random(n) < generation.missing_rate] = np.nan

        arrays[column] = np.asarray(values, dtype=float)

    rows: list[dict[str, float | None]] = []
    for i in range(n):
        row: dict[str, float | None] = {}
        for column in reference.columns:
            value = float(arrays[column][i])
            row[column] = None if np.isnan(value) else value
        rows.append(row)

    return ObservationResult(
        columns=list(reference.columns),
        units=dict(reference.units),
        arrays=arrays,
        rows=rows,
        checksum="",
        noise=noise_meta,
    )
