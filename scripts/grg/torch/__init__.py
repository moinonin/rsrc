"""Differentiable PyTorch Structural Geometry Optimization (SGO) modules.

Requires the optional ``torch`` dependency: ``pip install grg[torch]``.
"""

from .dual_cosine import DualCosineSGOLoss
from .loss import TorchSGOLoss
from .metrics import (
    compute_structural_alpha,
    torch_apply_utility_transformation,
    torch_calculate_cofactor_matrix_3x3,
    torch_calculate_probability_sgo_matrix,
    torch_calculate_ranking_score,
    torch_calculate_sgo_divergence,
    torch_evaluate_structural_geometry,
)
from .probability import TorchProbabilitySGO

__all__ = [
    "DualCosineSGOLoss",
    "TorchProbabilitySGO",
    "TorchSGOLoss",
    "compute_structural_alpha",
    "torch_apply_utility_transformation",
    "torch_calculate_cofactor_matrix_3x3",
    "torch_calculate_probability_sgo_matrix",
    "torch_calculate_ranking_score",
    "torch_calculate_sgo_divergence",
    "torch_evaluate_structural_geometry",
]
