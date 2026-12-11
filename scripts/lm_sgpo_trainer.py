#!/usr/bin/env python3
"""
LM SGPO Trainer - Language Model fine-tuning with GRG Structural Geometry Optimization.

This trainer adapts the CartPole SGPO trainer for language model fine-tuning,
using GRG composite confidence as the reward signal and structural alpha
for trajectory-aware regularization.
"""

import math
from copy import deepcopy
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch_controller import GRGController

# Import from local GRG modules (copied from GRG examples)
from torch_loss import TorchSGOLoss

EPS = 1e-12


@dataclass
class LM_SGPOConfig:
    """Configuration for LM SGPO Trainer."""
    # Model
    model_id: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    value_head_dim: int = 256
    device: str = "auto"  # "auto" | "mps" | "cuda" | "cpu"
    
    # Model loading
    load_in_4bit: bool = False
    use_lora: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list = None  # defaults to attention q,v projections
    
    # Training
    lr: float = 1e-5
    lambda_sgo: float = 0.1
    gamma: float = 0.99
    gae_lambda: float = 0.95
    eps_clip: float = 0.2
    k_epochs: int = 4
    max_grad_norm: float = 1.0
    
    # GRG
    alpha_window: int = 16
    alpha_threshold_mult: float = 1.5
    steering_enabled: bool = True
    grg_profile: str = "lm_rl"
    
    # Rollout
    rollout_batch_size: int = 4
    max_tokens: int = 256
    temperature: float = 0.8
    top_p: float = 0.9
    
    # SGO Loss
    sgo_loss_module: str = "dual_cosine"
    sgo_dual_cosine_variant: str = "pure"  # "pure" (scale-invariant) | "anchored" (hinge)
    sgo_utility_power: float = 1.1
    sgo_ranking_profile: str = "balanced"
    sgo_dual_cosine_k: int = 2
    sgo_dual_cosine_w_alpha: float = 1.0
    sgo_dual_cosine_w_coupling: float = 0.1


class LMWithValueHead(nn.Module):
    """Language model with added value head for critic."""
    
    def __init__(self, base_model: nn.Module, value_head_dim: int = 256):
        super().__init__()
        self.base_model = base_model
        self.hidden_size = base_model.config.hidden_size
        
        # Value head: takes last token hidden state, outputs scalar value
        self.value_head = nn.Sequential(
            nn.Linear(self.hidden_size, value_head_dim),
            nn.ReLU(),
            nn.Linear(value_head_dim, 1)
        )
        
    def forward(self, input_ids, cache=None, **kwargs):
        """Forward pass returning (logits, values). Values are per-token scalar, shape (batch, seq_len)."""
        # Always request hidden states so the value head has features per token.
        kwargs.pop("output_hidden_states", None)
        outputs = self.base_model(input_ids, output_hidden_states=True, **kwargs)
        
        # Extract logits
        if hasattr(outputs, 'logits'):
            logits = outputs.logits
        elif isinstance(outputs, tuple):
            logits = outputs[0]
        else:
            logits = outputs
        
        # Get last-layer hidden states: (batch, seq_len, hidden)
        hidden_states = None
        if hasattr(outputs, 'hidden_states') and outputs.hidden_states:
            hidden_states = outputs.hidden_states[-1]
        elif isinstance(outputs, tuple) and len(outputs) > 1 and isinstance(outputs[1], tuple):
            hs = outputs[1]
            if hs:
                hidden_states = hs[-1]
        
        if hidden_states is not None:
            # Value per token position -> (batch, seq_len)
            # Cast to float32 first: mixed bf16-in/float32-weight matmul
            # produces NaN on Apple MPS.
            values = self.value_head(hidden_states.float()).squeeze(-1)
        else:
            # Fallback: a scalar bias per position using logits (won't be great, but keeps shapes)
            values = logits.mean(dim=-1).float()
        
        return logits, values
    
    def get_hidden_states(self, input_ids, cache=None):
        """Get hidden states for rollout storage."""
        outputs = self.base_model(input_ids, cache=cache, output_hidden_states=True)
        if hasattr(outputs, 'hidden_states') and outputs.hidden_states:
            return outputs.hidden_states[-1]  # Last layer
        return outputs[0] if isinstance(outputs, tuple) else outputs


class LM_SGPOTrainer:
    """
    Language Model SGPO Trainer with GRG-based structural regularization.
    
    This trainer uses PPO with SGO loss regularization, where the reward
    is derived from GRG composite confidence (model_prob × structural_confidence).
    """
    
    def __init__(self, config: LM_SGPOConfig):
        self.config = config
        requested = (getattr(config, "device", None) or "auto").lower()
        if requested == "auto":
            self.device = torch.device("mps" if torch.backends.mps.is_available()
                                       else "cuda" if torch.cuda.is_available()
                                       else "cpu")
        else:
            if requested == "mps" and not torch.backends.mps.is_available():
                raise RuntimeError("Requested device 'mps' but MPS is not available")
            if requested == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("Requested device 'cuda' but CUDA is not available")
            self.device = torch.device(requested)
        
        # Load model and tokenizer
        from transformers import AutoModelForCausalLM, AutoTokenizer
        print(f"Loading {config.model_id} on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_id)
        
        # Model loading with 4-bit and LoRA support
        load_kwargs = {
            "torch_dtype": torch.bfloat16,
        }
        
        if config.load_in_4bit and self.device.type == "cuda":
            from transformers import BitsAndBytesConfig
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
            load_kwargs["device_map"] = "auto"
        else:
            load_kwargs["device_map"] = "auto" if self.device.type == "cuda" else None
        
        base_model = AutoModelForCausalLM.from_pretrained(
            config.model_id,
            **load_kwargs
        )
        
        if self.device.type != "cuda" and not config.load_in_4bit:
            base_model = base_model.to(self.device)
        
        # Apply LoRA if requested
        if config.use_lora:
            from peft import LoraConfig, TaskType, get_peft_model
            if config.lora_target_modules is None:
                target_modules = ["q_proj", "v_proj"]  # standard attention
            else:
                target_modules = config.lora_target_modules
            
            lora_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=config.lora_r,
                lora_alpha=config.lora_alpha,
                lora_dropout=config.lora_dropout,
                target_modules=target_modules,
            )
            base_model = get_peft_model(base_model, lora_config)
            print(f"Applied LoRA (r={config.lora_r}, alpha={config.lora_alpha}) to {target_modules}")
            base_model.print_trainable_parameters()
        
        if self.device.type != "cuda" and not config.load_in_4bit:
            base_model = base_model.to(self.device)
        
        # Wrap with value head
        self.model = LMWithValueHead(base_model, config.value_head_dim).to(self.device)
        self.model_old = deepcopy(self.model).to(self.device)
        self.model_old.eval()
        
        # Optimizer - only trainable params (important for LoRA)
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        print(f"Optimizing {sum(p.numel() for p in trainable_params):,} trainable params / {sum(p.numel() for p in self.model.parameters()):,} total")
        self.optimizer = AdamW(trainable_params, lr=config.lr)
        
        # SGO Loss
        self.sgo_loss_fn = TorchSGOLoss(
            lambda_sgo=config.lambda_sgo,
            loss_module=config.sgo_loss_module,
            utility_power=config.sgo_utility_power,
            ranking_profile=config.sgo_ranking_profile,
            dual_cosine_k=config.sgo_dual_cosine_k,
            dual_cosine_w_alpha=config.sgo_dual_cosine_w_alpha,
            dual_cosine_w_coupling=config.sgo_dual_cosine_w_coupling,
            dual_cosine_variant=config.sgo_dual_cosine_variant,
        ).to(self.device)
        
        # GRG Controller
        self.grg_controller = GRGController(
            self.optimizer, 
            base_lr=config.lr, 
            profile=config.grg_profile
        )
        
        # AlphaMomentumTracker config for rollout
        self.tracker_config = {
            "alpha_window": config.alpha_window,
            "alpha_threshold_mult": config.alpha_threshold_mult,
        }
        
        # Training state
        self.global_step = 0
        self.rollout_buffer = []
        
    @staticmethod
    def _gather_token_logprobs(logprobs: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        """Gather the log-probability of chosen tokens along the last (vocab) axis.

        ``torch.gather`` on Apple MPS hard-asserts in Metal for large bf16
        vocab tensors (e.g. Qwen's 151936 vocab):
        ``[MPSTemporaryNDArray initWithDevice:descriptor:] total bytes > 2**32``.
        Advanced indexing is MPS-safe and keeps the autograd graph intact.
        """
        tokens = tokens.long()
        # Accept both (...,) and (..., 1) token shapes; return the (...,) shape.
        if tokens.shape == logprobs.shape:
            tokens = tokens.squeeze(-1)
        elif tokens.dim() == logprobs.dim() and tokens.shape[-1] == 1:
            tokens = tokens.squeeze(-1)
        if logprobs.device.type == "mps":
            flat_logprobs = logprobs.reshape(-1, logprobs.shape[-1])
            flat_idx = tokens.reshape(-1)
            rows = torch.arange(flat_logprobs.shape[0], device=logprobs.device)
            return flat_logprobs[rows, flat_idx].reshape(tokens.shape)
        return logprobs.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)

    def generate_rollout(self, prompts: list[str]) -> list[dict]:
        """
        Generate completions and collect trajectory data for PPO update.
        
        Returns list of dicts with keys:
        - input_ids: token IDs of the full sequence (prompt + completion), 1D
        - action_token_ids: the sampled token IDs (each is the NEXT token), 1D
        - logprobs: log probabilities of chosen tokens under old policy, 1D
        - values: critic values for each token, 1D
        - rewards: GRG composite confidence per token, 1D
        - returns: GAE returns, 1D
        - advantages: normalized GAE advantages, 1D
        """
        self.model.eval()
        self.model_old.eval()
        
        results = []
        
        with torch.no_grad():
            for prompt in prompts:
                # Tokenize prompt
                prompt_ids = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)
                
                # Initialize GRG EarlyWarningSystem for this sequence
                from grg import EarlyWarningSystem
                ews = EarlyWarningSystem(
                    window_size=self.config.alpha_window,
                    alpha_ema=0.3,
                    k=5,
                    mu=3.0,
                    nu=1.0,
                    lambda_=0.1,
                    safety_floor=0.10,
                    panic_threshold=-0.02,
                    threshold=0.50,
                )
                tracker = ews.tracker
                
                # Generate tokens
                action_tokens_list = []
                logprobs_list = []
                values_list = []
                rewards_list = []
                
                input_ids = prompt_ids
                
                for step in range(self.config.max_tokens):
                    # Forward pass with old policy
                    logits, values = self.model_old(input_ids)
                    
                    # Get logits for last token
                    next_logits = logits[:, -1, :] / self.config.temperature
                    logprobs = F.log_softmax(next_logits, dim=-1)
                    
                    # Sample token
                    probs = torch.softmax(next_logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)
                    
                    # Store action token and its logprob
                    # Clamp to valid vocab range to guard against MPS multinomial artifacts
                    next_token_clamped = torch.clamp(
                        next_token, 0, self.tokenizer.vocab_size - 1
                    )
                    action_tokens_list.append(next_token_clamped.squeeze(-1))
                    token_logprob = self._gather_token_logprobs(logprobs, next_token_clamped)
                    logprobs_list.append(token_logprob)
                    
                    # Value (critic)
                    values_list.append(values[:, -1])
                    
                    # Update input_ids
                    input_ids = torch.cat([input_ids, next_token_clamped], dim=1)
                    
                    # GRG reward: certainty-based composite confidence
                    logprob_val = token_logprob.item()
                    certainty = math.exp(min(0.0, float(logprob_val)))
                    ews.push(certainty)
                    
                    stats = tracker.get_stats(v_panic=-0.02, floor=0.10)
                    model_prob = math.exp(logprob_val)
                    alpha_h = stats.get("alpha", 1.0)
                    v_alpha = stats.get("v_alpha", 0.0)
                    # Clamp to keep reward finite and stable
                    if not math.isfinite(alpha_h):
                        alpha_h = 0.0
                    if not math.isfinite(v_alpha):
                        v_alpha = 0.0
                    composite = float(model_prob) * max(0.5, min(1.5, alpha_h * (1 + max(0.0, v_alpha))))
                    rewards_list.append(composite)
                    
                    # Stop on EOS
                    if next_token.item() == self.tokenizer.eos_token_id:
                        break
                
                # Stack trajectory tensors (all 1D, same length T)
                action_tokens = torch.cat(action_tokens_list)
                logprobs = torch.cat(logprobs_list)
                values = torch.cat(values_list)
                rewards = torch.tensor(rewards_list, device=self.device, dtype=torch.float32)
                T = values.shape[0]
                
                # Truncate to matching length just in case
                n = min(T, action_tokens.shape[0], logprobs.shape[0], rewards.shape[0])
                action_tokens = action_tokens[:n]
                logprobs = logprobs[:n]
                values = values[:n]
                rewards = rewards[:n]
                
                # GAE
                advantages = self._compute_gae(rewards, values)
                returns = advantages + values
                
                # Normalize advantages (guard against zero std)
                std = advantages.std()
                if torch.isfinite(std) and std.item() > EPS:
                    advantages = (advantages - advantages.mean()) / (std + EPS)
                else:
                    advantages = torch.zeros_like(advantages)
                
                results.append({
                    "input_ids": input_ids.squeeze(0).detach(),
                    "action_tokens": action_tokens.detach(),
                    "logprobs": logprobs.detach(),
                    "values": values.detach(),
                    "rewards": rewards.detach(),
                    "returns": returns.detach(),
                    "advantages": advantages.detach(),
                })
        
        self.model.train()
        return results
    
    def _compute_gae(self, rewards: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        """Compute Generalized Advantage Estimation."""
        gamma = self.config.gamma
        gae_lambda = self.config.gae_lambda
        
        advantages = torch.zeros_like(rewards)
        gae = 0.0
        
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = 0.0
            else:
                next_value = values[t + 1]
            
            delta = rewards[t] + gamma * next_value - values[t]
            gae = delta + gamma * gae_lambda * gae
            advantages[t] = gae
        
        return advantages
    
    def update(self, rollout_data: list[dict]) -> dict[str, float]:
        """
        Perform PPO update with SGO regularization.
        
        Args:
            rollout_data: List of trajectory dicts from generate_rollout
            
        Returns:
            Dictionary of loss metrics
        """
        self.model.train()
        
        # Concatenate all trajectories into flattened 1D buffers
        all_action_tokens = torch.cat([d["action_tokens"] for d in rollout_data]).long().reshape(-1).to(self.device)
        all_logprobs_old = torch.cat([d["logprobs"] for d in rollout_data]).reshape(-1).to(self.device)
        all_advantages = torch.cat([d["advantages"] for d in rollout_data]).reshape(-1).to(self.device)
        all_returns = torch.cat([d["returns"] for d in rollout_data]).reshape(-1).to(self.device)
        
        total_loss = 0.0
        total_ppo_loss = 0.0
        total_sgo_loss = 0.0
        total_value_loss = 0.0
        
        for epoch in range(self.config.k_epochs):
            # Recompute new-policy logprobs/values trajectory-by-trajectory
            # to correctly align action logits with the stored action tokens.
            new_logprobs_list = []
            new_values_list = []
            for d in rollout_data:
                seq = d["input_ids"].long().to(self.device)  # 1D
                actions = d["action_tokens"].long().to(self.device)  # 1D (T)
                n = actions.shape[0]
                # Batch: (1, len) so we get sequential logits
                logits, values = self.model(seq.unsqueeze(0))
                # logits: (1, len, vocab). Token actions[0] was predicted at len - n - 1,
                # ..., actions[n-1] at len - 2.
                if seq.numel() > n:
                    logits_last = logits[:, -n - 1 : -1, :].squeeze(0)  # (n, vocab)
                    v = values[:, -n - 1 : -1].squeeze(0)  # (n)
                else:
                    logits_last = logits[:, :n, :].squeeze(0)  # (n, vocab)
                    v = values[:, :n].squeeze(0)  # (n)
                logprobs_all = F.log_softmax(logits_last / self.config.temperature, dim=-1)
                action_logprobs = self._gather_token_logprobs(logprobs_all, actions)  # (n)
                new_logprobs_list.append(action_logprobs)
                new_values_list.append(v)
            
            new_logprobs = torch.cat(new_logprobs_list)
            new_values = torch.cat(new_values_list)
            
            # Align shapes defensively
            m = min(new_logprobs.shape[0], all_logprobs_old.shape[0], all_advantages.shape[0], all_returns.shape[0], new_values.shape[0])
            new_logprobs = new_logprobs[:m]
            all_lp_old = all_logprobs_old[:m]
            adv = all_advantages[:m]
            ret = all_returns[:m]
            new_values = new_values[:m]
            
            # Guard against NaN in inputs (e.g., advantage)
            if not torch.isfinite(new_logprobs).all() or not torch.isfinite(all_lp_old).all():
                ppo_loss = torch.tensor(0.0, device=self.device)
            else:
                # PPO clipped ratio
                ratios = torch.exp(new_logprobs - all_lp_old)
                ratios = torch.clamp(ratios, 1e-8, 1e8)
                surr1 = ratios * adv
                surr2 = torch.clamp(ratios, 1 - self.config.eps_clip, 1 + self.config.eps_clip) * adv
                ppo_loss = -torch.min(surr1, surr2).mean()
            
            # Value loss
            if torch.isfinite(new_values).all() and torch.isfinite(ret).all():
                value_loss = F.mse_loss(new_values.float(), ret.float())
            else:
                value_loss = torch.tensor(0.0, device=self.device)
            
            # SGO regularization on differentiable policy outcomes:
            # For dual_cosine, use per-token policy log-ratio * advantage
            # (per DUAL_COSINE_REGULARIZATION.md eq. 5.2) when advantages are
            # non-zero, falling back to centered log-probs so gradients stay alive.
            if self.config.sgo_loss_module == "dual_cosine":
                # (new_logprobs - all_lp_old) is 0 on epoch 0 before first step;
                # adding centered log-prob confidence gives an immediate directional signal.
                log_ratio = (new_logprobs - all_lp_old).float()
                conf_centered = (new_logprobs - new_logprobs.mean()).float()
                diff_outcomes = log_ratio * adv.float() + conf_centered
            else:
                diff_outcomes = (new_logprobs - new_logprobs.mean()).float()
            
            base_loss = ppo_loss + 0.5 * value_loss
            sgo_loss = self.sgo_loss_fn(diff_outcomes, base_loss)
            loss = sgo_loss
            
            # Guard against NaN total loss
            if not torch.isfinite(loss):
                loss = base_loss
            
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
            self.optimizer.step()
            
            total_loss += loss.item()
            total_ppo_loss += ppo_loss.item()
            total_value_loss += value_loss.item()
            total_sgo_loss += (sgo_loss.detach() - base_loss.detach()).item()
        
        # Structural steering
        if self.config.steering_enabled:
            alpha_health = self.sgo_loss_fn.get_last_alpha()
            if not math.isfinite(alpha_health):
                alpha_health = 0.5
            # Clamp alpha_health to [0.3, 0.9] so steering stays in a sane band
            alpha_health = max(0.3, min(0.9, alpha_health))
            steering_info = self.grg_controller.step(alpha_health)
            self.sgo_loss_fn.lambda_sgo = self.grg_controller.get_lambda_sgo()
        else:
            steering_info = {}
        
        # Sync old policy
        self.model_old.load_state_dict(self.model.state_dict())
        self.model_old.eval()
        
        self.global_step += 1
        
        return {
            "total_loss": total_loss / self.config.k_epochs,
            "ppo_loss": total_ppo_loss / self.config.k_epochs,
            "value_loss": total_value_loss / self.config.k_epochs,
            "sgo_loss": total_sgo_loss / self.config.k_epochs,
            "steering": steering_info,
            "step": self.global_step,
        }
    
    def train_step(self, prompts: list[str]) -> dict[str, float]:
        """Complete training step: rollout + update."""
        rollout_data = self.generate_rollout(prompts)
        metrics = self.update(rollout_data)
        return metrics


# Export
__all__ = [
    "LM_SGPOConfig",
    "LMWithValueHead",
    "LM_SGPOTrainer",
]