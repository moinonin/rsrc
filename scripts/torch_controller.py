#!/usr/bin/env python3
"""
GRG Controller for PyTorch - Learning rate and lambda scheduling based on structural health.
"""


import torch.optim as optim


class GRGController:
    """
    Controller that adjusts learning rate and SGO regularization strength
    based on trajectory structural health (alpha).
    
    Mirrors the steering logic from the CartPole SGPO trainer.
    """
    
    def __init__(
        self,
        optimizer: optim.Optimizer,
        base_lr: float = 1e-4,
        profile: str = "lm_rl",
    ):
        self.optimizer = optimizer
        self.base_lr = base_lr
        self.profile = profile
        
        # Profile configurations
        self.profiles = {
            "lm_rl": {
                "alpha_healthy_threshold": 0.75,
                "alpha_critical_threshold": 0.3,
                "lr_scale_min": 0.1,
                "lr_scale_max": 2.0,
                "lambda_sgo_min": 0.01,
                "lambda_sgo_max": 0.5,
                "lambda_sgo_scale_up": 1.5,
                "lambda_sgo_scale_down": 0.8,
            },
            "conservative": {
                "alpha_healthy_threshold": 0.8,
                "alpha_critical_threshold": 0.4,
                "lr_scale_min": 0.2,
                "lr_scale_max": 1.5,
                "lambda_sgo_min": 0.02,
                "lambda_sgo_max": 0.3,
                "lambda_sgo_scale_up": 1.3,
                "lambda_sgo_scale_down": 0.9,
            },
        }
        
        self.config = self.profiles.get(profile, self.profiles["lm_rl"])
        self.current_lambda_sgo = self.config["lambda_sgo_min"]
        self._last_alpha = 1.0
        
    def step(self, alpha_health: float) -> dict[str, float]:
        """
        Adjust LR and lambda_sgo based on structural health.
        
        Args:
            alpha_health: Structural alpha metric (higher = healthier)
            
        Returns:
            Dict with adjustment info
        """
        self._last_alpha = alpha_health
        cfg = self.config
        
        # Determine health state
        if alpha_health >= cfg["alpha_healthy_threshold"]:
            # Healthy: increase LR, decrease lambda_sgo
            lr_scale = min(cfg["lr_scale_max"], 1.0 + 0.1 * (alpha_health - cfg["alpha_healthy_threshold"]))
            self.current_lambda_sgo = max(cfg["lambda_sgo_min"], self.current_lambda_sgo * cfg["lambda_sgo_scale_down"])
            health_state = "healthy"
            
        elif alpha_health <= cfg["alpha_critical_threshold"]:
            # Critical: decrease LR, increase lambda_sgo
            lr_scale = max(cfg["lr_scale_min"], 1.0 - 0.2 * (cfg["alpha_critical_threshold"] - alpha_health))
            self.current_lambda_sgo = min(cfg["lambda_sgo_max"], self.current_lambda_sgo * cfg["lambda_sgo_scale_up"])
            health_state = "critical"
            
        else:
            # Marginal: slight adjustments
            lr_scale = 1.0
            health_state = "marginal"
        
        # Apply LR scaling
        new_lr = self.base_lr * lr_scale
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = new_lr
        
        return {
            "alpha_health": alpha_health,
            "health_state": health_state,
            "lr_scale": lr_scale,
            "new_lr": new_lr,
            "lambda_sgo": self.current_lambda_sgo,
        }
    
    def get_lambda_sgo(self) -> float:
        return self.current_lambda_sgo
    
    def get_last_alpha(self) -> float:
        return self._last_alpha
    
    def reset(self):
        self.current_lambda_sgo = self.config["lambda_sgo_min"]
        self._last_alpha = 1.0
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = self.base_lr


# Export
__all__ = ["GRGController"]