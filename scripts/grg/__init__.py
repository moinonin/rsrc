"""
GRG (Geometric Reasoning Governor) — Domain-general structural monitoring and governance.

Provides Structural Geometry Optimization (SGO), streaming Early Warning (EWI),
kinematic alpha-drift tracking, autonomous agent trajectory governance, and
LLM token-stream intervention.

Core Components:
- EarlyWarningSystem: Streaming collapse / regime-flip detector combining
  EMA kinematics (-v_alpha, -m_alpha) and rolling SGO coupling (rho_pn_sq).
  Calibrated via the preliminary 3:1 Universal Law (threshold=1.0,
  lambda_=0.10, mu=3*nu, nu~=0.225/|v_crit|).
- AlphaMomentumTracker: Real-time EMA first/second derivative tracker for any
  bounded integrity metric or boundary-distance coordinate.
- SGO Metrics: Moment-matrix (calculate_moment_sgo_metrics, compute_sgo_matrix)
  and cross-sectional (evaluate_structural_geometry) geometry metrics.
- AgentTrajectoryGovernor: Multi-turn governance (PROCEED/WARN/HINT/ROLLBACK/ABORT)
  for tool-using autonomous agents.
- InterventionSampler: Token-level LLM decoding governor with n-gram blocking,
  velocity triggering, and recovery.
- Configuration & CLI: Profile-based settings (get_config) and ``grg`` CLI.
"""

__version__ = "0.2.9"

from grg.agent_governor import (
    AgentStepTelemetry,
    AgentTrajectoryGovernor,
    GovernorAction,
    GovernorDecision,
)
from grg.cliff_governor import CliffDecision, CliffGovernor
from grg.config import get_config
from grg.early_warning import EarlyWarningSystem, EWIReading
from grg.intervention import (
    CandidateBatch,
    GenerationResult,
    InterventionConfig,
    InterventionSampler,
    TokenTelemetry,
)
from grg.metrics import (
    RANKING_PROFILES,
    # Trackers (GRG Core)
    AlphaMomentumTracker,
    StructuralTracker,
    # Utility
    apply_utility_transformation,
    calculate_cofactor_matrix,
    # Entropy & Probability
    calculate_entropy,
    calculate_moment_sgo_metrics,
    # Structural Metrics
    calculate_normalized_structure_metrics,
    calculate_positive_alpha_penalty,
    calculate_probability_sgo_matrix,
    # Ranking & Diagnostics
    calculate_ranking_score,
    calculate_regime_aware_ideal,
    calculate_sgo_divergence,
    compute_distributional_concentration,
    # Core SGO Matrix Functions
    compute_sgo_matrix,
    compute_structural_alpha,
    evaluate_balance_diagnostics,
    evaluate_cofactors_norm_diff_diagnostics,
    # Distributional Analysis
    evaluate_distributional_geometry,
    evaluate_structural_geometry,
    extract_matrix_alpha,
)

__all__ = [
    # Core SGO Matrix Functions
    "compute_sgo_matrix",
    "compute_structural_alpha",
    "calculate_moment_sgo_metrics",
    "evaluate_structural_geometry",
    # Structural Metrics
    "calculate_normalized_structure_metrics",
    "extract_matrix_alpha",
    "calculate_cofactor_matrix",
    "calculate_regime_aware_ideal",
    # Ranking & Diagnostics
    "calculate_ranking_score",
    "calculate_positive_alpha_penalty",
    "evaluate_balance_diagnostics",
    "evaluate_cofactors_norm_diff_diagnostics",
    # Entropy & Probability
    "calculate_entropy",
    "calculate_probability_sgo_matrix",
    "calculate_sgo_divergence",
    # Distributional Analysis
    "evaluate_distributional_geometry",
    "compute_distributional_concentration",
    # Utility
    "apply_utility_transformation",
    # Trackers (GRG Core)
    "AlphaMomentumTracker",
    "StructuralTracker",
    # Ranking Profiles
    "RANKING_PROFILES",
    # Config
    "get_config",
    # Intervention Sampler
    "InterventionSampler",
    "InterventionConfig",
    "GenerationResult",
    "TokenTelemetry",
    "CandidateBatch",
    "EarlyWarningSystem",
    "EWIReading",
    "CliffGovernor",
    "CliffDecision",
    # Agent Trajectory Governor
    "AgentTrajectoryGovernor",
    "GovernorAction",
    "AgentStepTelemetry",
    "GovernorDecision",
    "__version__",
]
