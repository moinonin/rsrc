"""Differentiable SGO Loss for PyTorch."""

import torch
import torch.nn as nn
import torch.nn.functional as functional
from torch_dual_cosine import AnchoredDualCosineSGOLoss, DualCosineSGOLoss
from torch_metrics import (
    torch_evaluate_structural_geometry,
)
from torch_probability import TorchProbabilitySGO

EPS = 1e-12


class TorchSGOLoss(nn.Module):
    """
    PyTorch module for active Structural Geometry Optimization.
    """

    def __init__(
        self,
        lambda_sgo: float = 0.1,
        metric_key: str = "alpha_s_sil",
        utility_power: float = 1.1,
        loss_module: str = "dual_cosine",  # "dual_cosine", "moment", "probability_fro", or "probability_kl"
        bins: int = 3,
        ranking_profile: str = "balanced",
        use_coupling_trajectory: bool = False,
        lambda_coupling: float = 0.0,
        coupling_k: int = 10,
        coupling_gradient: bool = False,
        dual_cosine_k: int = 2,
        dual_cosine_w_alpha: float = 1.0,
        dual_cosine_w_coupling: float = 0.1,
        dual_cosine_variant: str = "pure",  # "pure" | "anchored"
        anchored_margin: float = 0.0,
        anchored_w_hinge: float = 1.0,
    ):
        super().__init__()
        self.lambda_sgo = lambda_sgo
        self.metric_key = metric_key
        self.utility_power = utility_power
        self.loss_module = loss_module
        self.ranking_profile = ranking_profile
        self.use_coupling_trajectory = use_coupling_trajectory
        self.lambda_coupling = lambda_coupling
        self.coupling_k = coupling_k
        self.coupling_gradient = coupling_gradient
        self.last_rho_sq: float | None = None
        self.last_alpha_health: float = 0.5

        if loss_module == "dual_cosine":
            if dual_cosine_variant == "anchored":
                self.dual_cosine_sgo = AnchoredDualCosineSGOLoss(
                    margin=anchored_margin,
                    w_hinge=anchored_w_hinge,
                    k=dual_cosine_k,
                    p=utility_power,
                    w_alpha=dual_cosine_w_alpha,
                    w_coupling=dual_cosine_w_coupling,
                )
            elif dual_cosine_variant == "pure":
                self.dual_cosine_sgo = DualCosineSGOLoss(
                    k=dual_cosine_k,
                    p=utility_power,
                    w_alpha=dual_cosine_w_alpha,
                    w_coupling=dual_cosine_w_coupling,
                )
            else:
                raise ValueError(
                    f"Unknown dual_cosine_variant '{dual_cosine_variant}' "
                    "(expected 'pure' or 'anchored')"
                )
        elif "probability" in loss_module:
            self.prob_sgo = TorchProbabilitySGO(bins=bins)
            # Ideal Target: [Win, Large]
            target = torch.zeros(3, bins)
            target[2, -1] = 1.0
            self.register_buffer("target", target)

    def get_last_alpha(self) -> float:
        """Return latest tracked alpha health scalar for GRG controller steering."""
        return float(self.last_alpha_health)

    def forward(self, outcomes: torch.Tensor, base_loss: torch.Tensor | None = None) -> torch.Tensor:
        """
        Calculate the combined loss with structural regularization.
        """
        prev_rho_sq = self.last_rho_sq
        self.last_rho_sq = None
        if self.loss_module == "dual_cosine":
            if outcomes.numel() < self.dual_cosine_sgo.k:
                structural_penalty = torch.tensor(0.0, device=outcomes.device, dtype=torch.float32, requires_grad=True)
                self.last_alpha_health = 0.5
            else:
                structural_penalty = self.dual_cosine_sgo(outcomes)
                self.last_alpha_health = self.dual_cosine_sgo.get_last_alpha()
                self.last_rho_sq = self.dual_cosine_sgo.last_rho_sq

        elif self.loss_module == "moment":
            positives = outcomes[outcomes > 0]
            negatives = outcomes[outcomes <= 0]

            if positives.shape[0] == 0 or negatives.shape[0] == 0:
                structural_penalty = torch.tensor(1.0, device=outcomes.device, requires_grad=True)
                self.last_alpha_health = 0.5
            else:
                metrics = torch_evaluate_structural_geometry(
                    positives, negatives, utility_power=self.utility_power, ranking_profile=self.ranking_profile
                )
                raw_metric = metrics.get(self.metric_key, torch.tensor(1.0, device=outcomes.device))
                structural_penalty = raw_metric / 2.0 if self.metric_key == "alpha_s_sil" else raw_metric
                self.last_alpha_health = float(
                    metrics.get("alpha_health", torch.tensor(0.5, device=outcomes.device)).detach().item()
                )

        elif self.loss_module == "probability_kl":
            p_obs = self.prob_sgo(outcomes)
            # PyTorch computes D(target || observed) for this argument order.
            # Use reduction="sum" because p_obs is a single (3, bins) joint distribution.
            structural_penalty = functional.kl_div(
                (p_obs + EPS).log(), self.target + EPS, reduction="sum", log_target=False
            )
            # Map unbounded KL in [0, inf) smoothly to alpha_health in (0, 1]
            # (with one-hot target, exp(-KL) ~= p_obs[target] in [0, 1])
            self.last_alpha_health = float(torch.exp(-torch.clamp(structural_penalty.detach(), min=0.0)).item())

        elif self.loss_module == "probability_fro":
            p_obs = self.prob_sgo(outcomes)
            structural_penalty = torch.sqrt(torch.sum((p_obs - self.target) ** 2) + EPS)
            # Frobenius distance between two distributions is in [0, sqrt(2)]; map to (0, 1]
            self.last_alpha_health = float(torch.clamp(1.0 - structural_penalty.detach() / (2.0**0.5), 0.0, 1.0).item())

        else:
            raise ValueError(f"Unknown SGO loss module: {self.loss_module}")

        # ── K-configurable coupling trajectory penalty (SGPO extension) ──
        coupling_penalty = torch.tensor(0.0, device=outcomes.device, requires_grad=True)
        if (
            self.use_coupling_trajectory
            and self.lambda_coupling > 0
            and self.coupling_k > 0
            and outcomes.numel() >= self.coupling_k
        ):
            K = int(self.coupling_k)
            # Chunk sequence into non-overlapping units of size K from the back
            # to ensure terminal rewards (which have highest variance) are included.
            num_chunks = outcomes.numel() // K
            if num_chunks > 0:
                chunks = outcomes[-num_chunks * K :].view(num_chunks, K)
                # Apply utility transform using self.utility_power
                p = self.utility_power
                signs = torch.sign(chunks)
                abs_chunks = torch.abs(chunks)
                transformed = signs * (abs_chunks**p)
                P_u = torch.sum(torch.clamp(transformed, min=0.0), dim=1)
                N_u = torch.sum(torch.clamp(-transformed, min=0.0), dim=1)
                E_PN = torch.mean(P_u * N_u)
                E_P2 = torch.mean(P_u**2)
                E_N2 = torch.mean(N_u**2)
                denom = E_P2 * E_N2 + 1e-12
                rho_sq = (E_PN**2) / denom
                # Direct coupling penalty (scale-invariant, bounded [0,1])
                coupling_penalty = self.lambda_coupling * rho_sq
                self.last_rho_sq = float(rho_sq.detach().cpu().item())
                # Coupling-velocity penalty: penalize positive change rho_sq(t) - rho_sq(t-1)
                if self.coupling_gradient and prev_rho_sq is not None:
                    coupling_penalty = coupling_penalty + self.lambda_coupling * torch.clamp(
                        rho_sq - prev_rho_sq, min=0.0
                    )

        reg_term = self.lambda_sgo * structural_penalty + coupling_penalty

        if base_loss is not None:
            return base_loss + reg_term
        return reg_term
