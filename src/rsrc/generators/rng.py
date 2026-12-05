"""Deterministic random-number derivation and identifier helpers."""

from __future__ import annotations

import hashlib

import numpy as np


def derive_rng(global_seed: int, seed_id: str, config_hash: str, index: int = 0) -> np.random.Generator:
    """Derive an independent RNG stream from public generation inputs."""
    material = f"{global_seed}|{seed_id}|{config_hash}|{index}".encode()
    digest = hashlib.sha256(material).digest()
    return np.random.default_rng(int.from_bytes(digest[:16], "big"))


def experiment_id(seed_id: str, config_hash: str, index: int) -> str:
    """Stable experiment identifier derived from the seed, config, and index."""
    material = f"{seed_id}|{config_hash}|{index}".encode()
    digest = hashlib.sha256(material).hexdigest()[:12]
    return f"rsrc-exp-{digest}"
