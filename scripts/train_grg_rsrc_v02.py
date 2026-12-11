#!/usr/bin/env python3
"""
RSRC-GRG v0.2 Training Pipeline — Standalone Verification Script

This script verifies the complete data pipeline from RSRC SFT data
through GRG's DualCosineSGOLoss and LM_SGPOTrainer interfaces.

Since torch is not available in this environment, this script:
1. Verifies all data loading and prompt building works
2. Shows the exact interfaces that would be used for training
3. Documents the configuration for 16GB VRAM macOS training

Actual training requires:
    pip install torch transformers accelerate peft
    (on macOS with MPS: torch will use Metal Performance Shaders)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Add local scripts to path
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
# NOTE: do NOT add SCRIPTS_DIR / "grg" to sys.path.
# It contains a local package named "torch" (scripts/grg/torch) which shadows the
# real PyTorch install, producing "No module named 'torch.nn'". GRG modules are
# imported as "grg.torch.*" instead.

# Try to import GRG components
GRG_AVAILABLE = False
try:
    from grg.torch.dual_cosine import DualCosineSGOLoss
    from grg.torch.loss import TorchSGOLoss
    GRG_AVAILABLE = True
    print("✅ GRG torch modules available")
except ImportError as e:
    print(f"⚠️  GRG torch modules not available: {e}")
    print("   (This is expected without torch installed)")

try:
    from lm_sgpo_trainer import LM_SGPOConfig, LM_SGPOTrainer, LMWithValueHead
    LM_SGPO_AVAILABLE = True
    print("✅ LM_SGPOTrainer available")
except ImportError as e:
    LM_SGPO_AVAILABLE = False
    print(f"⚠️  LM_SGPOTrainer not available: {e}")


# =============================================================================
# RSRC Data Pipeline (Pure Python, no torch required)
# =============================================================================

RSRC_PATH = Path(__file__).resolve().parent.parent


from rsrc_prompts import DEFAULT_PROMPT_FORMAT, build_prompt_text


def build_training_prompts(
    sft_path: Path,
    task_types: list[str] = None,
    max_samples: int = None,
    include_system: bool = True,
    prompt_format: str = DEFAULT_PROMPT_FORMAT,
) -> list[str]:
    """Build training prompts from RSRC SFT JSONL."""
    if task_types is None:
        task_types = ["tool_selection"]

    items = []
    with open(sft_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if item["task_type"] in task_types:
                items.append(item)

    if max_samples:
        items = items[:max_samples]

    return [
        build_prompt_text(item, prompt_format=prompt_format, include_system=include_system)
        for item in items
    ]


def extract_tool_call_target(item: dict[str, Any]) -> str:
    """Extract the assistant tool call from an SFT item."""
    for msg in item["messages"]:
        if msg["role"] == "assistant" and msg["content"].strip().startswith("{"):
            return msg["content"].strip()
    return ""


def section_data(
    sft_path: Path,
    section: int,
    max_samples: int,
    task_types: list[str] = None,
) -> list[dict[str, Any]]:
    """Section RSRC data for progressive pipeline verification."""
    if task_types is None:
        task_types = ["tool_selection"]

    items = []
    with open(sft_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if item["task_type"] in task_types:
                items.append(item)

    if max_samples:
        items = items[:max_samples]

    return items


def verify_data_pipeline(section: int = 1, max_samples: int = None):
    """Verify the complete RSRC data pipeline."""
    sft_path = RSRC_PATH / "data" / "curated" / "sft.train.jsonl"

    if not sft_path.exists():
        print(f"❌ SFT train file not found: {sft_path}")
        return False

    section_defaults = {1: 8, 2: 64, 3: 448}
    if max_samples is None:
        max_samples = section_defaults.get(section, 8)

    print(f"\n=== RSRC Data Pipeline Verification: Section {section} ===")
    print(f"SFT file: {sft_path}")
    print(f"Max samples: {max_samples}")

    items = section_data(sft_path, section, max_samples)
    print(f"Loaded {len(items)} tool_selection samples")

    prompts = build_training_prompts(sft_path, max_samples=max_samples)
    print(f"Built {len(prompts)} training prompts")

    # Verify prompt structure
    if prompts:
        print("\n--- Sample Prompt (first 300 chars) ---")
        print(prompts[0][:300])
        print("...")

        # Verify tool call extraction
        tool_calls = 0
        for item in items:
            target = extract_tool_call_target(item)
            if target:
                tool_calls += 1
        print(f"\nSamples with extractable tool calls: {tool_calls}/{len(items)}")

        # Show sample tool call
        for item in items:
            target = extract_tool_call_target(item)
            if target:
                print("\n--- Sample Tool Call Target ---")
                print(target[:200])
                print("...")
                break

    # Verify splits
    for split_name in ["train", "validation", "test"]:
        split_path = RSRC_PATH / "data" / "curated" / f"sft.{split_name}.jsonl"
        if split_path.exists():
            count = sum(1 for _ in open(split_path))
            print(f"\nSplit {split_name}: {count} total samples")

    return True


# =============================================================================
# GRG Training Configuration (Documentation)
# =============================================================================

GRG_TRAINING_CONFIG_DOC = """
# RSRC-GRG v0.2 Training Configuration for 16GB VRAM macOS

## Model Selection
- **Recommended**: Qwen/Qwen2.5-Coder-1.5B-Instruct (~3.5GB params in bf16)
- **Alternative**: Qwen/Qwen2.5-Coder-0.5B-Instruct (~1.2GB params)
- **LoRA**: Required for 16GB VRAM (r=16, alpha=32, target: q_proj, v_proj)

## GRG DualCosineSGOLoss Config
- k=2 (chunk size, best per grpo_sgo_k_sweep.py)
- p=1.1 (utility power)
- w_alpha=1.0, w_coupling=0.1 (coupling <= 0.1 * w_alpha rule)
- ideal_alpha=-1.0

## Loss Variant (default: pure dual cosine)
- `--sgo-variant pure` (default): scale-invariant DualCosineSGOLoss. Training
  uses this variant.
- `--sgo-variant anchored` (opt-in): AnchoredDualCosineSGOLoss adds a
  magnitude hinge (`margin=0.0`, `w_hinge=1.0`). It deliberately breaks scale
  invariance to avoid the single-sign gradient dead zone, but is not the
  default here.

## Checkpoints (LoRA)
- With `--use-lora`, step/best checkpoints contain adapter weights only
  (a few MB), plus optimizer state and config for resume.
- A portable PEFT directory is exported to `section_N/best_adapter/` and
  `section_N/final_adapter/`, loadable with
  `PeftModel.from_pretrained(base_model, adapter_dir)`.

## LM_SGPOConfig
- lr=1e-5
- lambda_sgo=0.1 (controlled by GRGController steering)
- gamma=0.99, gae_lambda=0.95
- eps_clip=0.2, k_epochs=4
- rollout_batch_size=2 (for 16GB VRAM)
- max_tokens=128
- temperature=0.8, top_p=0.9

## GRGController Profile
- grg_profile="lm_rl"
- alpha_window=16
- alpha_threshold_mult=1.5

## Memory Estimate (Qwen2.5-1.5B + LoRA)
- Model weights (bf16): ~3.5 GB
- LoRA adapters: ~100 MB
- Activations (batch=2, seq=128): ~2-3 GB
- Optimizer states: ~1-2 GB
- **Total: ~7-8 GB** (fits in 16GB with headroom)

## Training Command Template
```bash
python scripts/train_grg_rsrc_v02.py \\
    --section 3 \\
    --steps 200 \\
    --model-id Qwen/Qwen2.5-Coder-1.5B-Instruct \\
    --use-lora \\
    --lora-r 16 \\
    --lora-alpha 32 \\
    --lr 1e-5 \\
    --rollout-batch-size 2 \\
    --max-tokens 128 \\
    --lambda-sgo 0.1 \\
    --sgo-k 2 \\
    --device mps \\
    --output-dir artifacts/grg_rsrc_v02
```
"""


# =============================================================================
# GRG Loss Function Interface Verification
# =============================================================================

def verify_grg_loss_interface():
    """Verify the GRG loss function interfaces match expectations."""
    if not GRG_AVAILABLE:
        print("\n=== GRG Loss Interface (Documentation) ===")
        print("""
from grg.torch.dual_cosine import DualCosineSGOLoss
from grg.torch.loss import TorchSGOLoss

# 1. DualCosineSGOLoss - Core scale-invariant loss
loss_fn = DualCosineSGOLoss(
    k=2,                    # chunk size
    p=1.1,                  # utility power
    w_alpha=1.0,            # directional win-maximizing weight
    w_coupling=0.1,         # symmetric P_u*N_u decoupling weight
    ideal_alpha=-1.0,       # target alignment (all wins)
)

# Forward pass
outcomes = torch.tensor([...])  # 1D tensor of outcome units
loss = loss_fn(outcomes)        # scalar loss

# Track alpha health (1 - cos^2(psi)) in [0, 1]
alpha_health = loss_fn.get_last_alpha()

# 2. AnchoredDualCosineSGOLoss - optional magnitude hinge
#    (not used by default; enable with --sgo-variant anchored)
anchored_loss = AnchoredDualCosineSGOLoss(
    margin=0.0,              # pure hinge (best per sweep)
    w_hinge=1.0,
    k=2, p=1.1,
    w_alpha=1.0, w_coupling=0.1,
)
loss = anchored_loss(outcomes)

# 3. TorchSGOLoss - High-level wrapper with steering
sgo_loss = TorchSGOLoss(
    lambda_sgo=0.1,
    loss_module="dual_cosine",
    dual_cosine_k=2,
    dual_cosine_w_alpha=1.0,
    dual_cosine_w_coupling=0.1,
)
# Combines base_loss + lambda_sgo * structural_penalty
total_loss = sgo_loss(diff_outcomes, base_loss)
lambda_sgo = sgo_loss.lambda_sgo  # Updated by GRGController
alpha_health = sgo_loss.get_last_alpha()
""")
        return

    print("\n=== GRG Loss Interface Verification ===")

    # Test DualCosineSGOLoss instantiation
    try:
        loss_fn = DualCosineSGOLoss(
            k=2,
            p=1.1,
            w_alpha=1.0,
            w_coupling=0.1,
            ideal_alpha=-1.0,
        )
        print("✅ DualCosineSGOLoss instantiation works")

        # Test with dummy outcomes (requires torch)
        import torch
        outcomes = torch.tensor([1.0, 0.5, -0.2, 0.8, 1.2, 0.3, -0.5, 0.9])
        loss = loss_fn(outcomes)
        print(f"✅ Forward pass works: loss={loss.item():.4f}")
        print(f"   Alpha health: {loss_fn.get_last_alpha():.4f}")
    except Exception as e:
        print(f"❌ DualCosineSGOLoss test failed: {e}")

    # Test AnchoredDualCosineSGOLoss
    try:
        from grg.torch.dual_cosine import AnchoredDualCosineSGOLoss
        anchored = AnchoredDualCosineSGOLoss(
            margin=0.0,
            w_hinge=1.0,
            k=2, p=1.1,
            w_alpha=1.0, w_coupling=0.1,
        )
        loss = anchored(outcomes)
        print(f"✅ AnchoredDualCosineSGOLoss works: loss={loss.item():.4f}")
    except Exception as e:
        print(f"❌ AnchoredDualCosineSGOLoss test failed: {e}")

    # Test TorchSGOLoss
    try:
        sgo_loss = TorchSGOLoss(
            lambda_sgo=0.1,
            loss_module="dual_cosine",
            dual_cosine_k=2,
            dual_cosine_w_alpha=1.0,
            dual_cosine_w_coupling=0.1,
        )
        base_loss = torch.tensor(0.5, requires_grad=True)
        diff_outcomes = torch.tensor([1.0, 0.5, -0.2, 0.8])
        total_loss = sgo_loss(diff_outcomes, base_loss)
        print(f"✅ TorchSGOLoss works: total_loss={total_loss.item():.4f}")
        print(f"   Updated lambda_sgo: {sgo_loss.lambda_sgo}")
    except Exception as e:
        print(f"❌ TorchSGOLoss test failed: {e}")


# =============================================================================
# LM_SGPOTrainer Interface Verification
# =============================================================================

def verify_lm_sgpo_trainer_interface():
    """Verify the LM_SGPOTrainer interface."""
    if not LM_SGPO_AVAILABLE:
        print("\n=== LM_SGPOTrainer Interface (Documentation) ===")
        print("""
from lm_sgpo_trainer import LM_SGPOConfig, LM_SGPOTrainer, LMWithValueHead

# 1. Configuration
config = LM_SGPOConfig(
    model_id="Qwen/Qwen2.5-Coder-1.5B-Instruct",
    use_lora=True,
    lora_r=16,
    lora_alpha=32,
    lr=1e-5,
    lambda_sgo=0.1,
    rollout_batch_size=2,
    max_tokens=128,
    sgo_loss_module="dual_cosine",
    sgo_dual_cosine_k=2,
    sgo_dual_cosine_w_alpha=1.0,
    sgo_dual_cosine_w_coupling=0.1,
    grg_profile="lm_rl",
)

# 2. Trainer
trainer = LM_SGPOTrainer(config)

# 3. Training step (rollout + update)
prompts = ["System: ...\n\nUser: Analyze this problem...", ...]
metrics = trainer.train_step(prompts)

# Returns dict with:
# - total_loss, ppo_loss, value_loss, sgo_loss
# - steering: {lambda_sgo, action, alpha_health}
# - step: global step count
""")
        return

    print("\n=== LM_SGPOTrainer Interface Verification ===")
    try:
        config = LM_SGPOConfig(
            model_id="Qwen/Qwen2.5-Coder-1.5B-Instruct",
            use_lora=True,
            lora_r=16,
            lora_alpha=32,
            lr=1e-5,
            lambda_sgo=0.1,
            rollout_batch_size=2,
            max_tokens=128,
        )
        print("✅ LM_SGPOConfig instantiation works")
        print(f"   Model: {config.model_id}")
        print(f"   LoRA: {config.use_lora} (r={config.lora_r}, alpha={config.lora_alpha})")
        print(f"   Device: {config.device}")
    except Exception as e:
        print(f"❌ LM_SGPOConfig test failed: {e}")

    # Full trainer requires torch + model loading - skip actual init


# =============================================================================
# Checkpointing (LoRA-adapter-only when LoRA is enabled)
# =============================================================================

def adapter_state_dict(trainer):
    """Return the trainable LoRA adapter weights only (no 1.5B base weights)."""
    from peft import get_peft_model_state_dict

    return get_peft_model_state_dict(trainer.model.base_model)


def save_checkpoint(trainer, path, step, metrics, config, include_optimizer=False):
    """Save a lightweight checkpoint.

    With LoRA the checkpoint stores adapter weights only (a few MB) instead of
    the full 2.9 GB base model. Step, config and metrics are always kept.
    Optimizer state is opt-in (`include_optimizer=True`) because its AdamW
    moments double the file size even though it is only needed to resume.
    Full weights are saved only when LoRA is off.
    """
    import torch

    payload = {
        "step": step,
        "config": config.__dict__,
        "metrics": metrics,
    }
    if include_optimizer:
        payload["optimizer_state"] = trainer.optimizer.state_dict()
    if config.use_lora:
        payload["adapter_state"] = adapter_state_dict(trainer)
        payload["checkpoint_format"] = "lora_adapter"
    else:
        payload["model_state"] = trainer.model.state_dict()
        payload["checkpoint_format"] = "full_model"
    torch.save(payload, path)
    return payload["checkpoint_format"], path.stat().st_size


def save_adapter_dir(trainer, directory):
    """Write a portable PEFT adapter directory (adapter_model.safetensors + config)."""
    if not trainer.config.use_lora:
        return None
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    trainer.model.base_model.save_pretrained(directory)
    return directory


def _fmt_mb(num_bytes: int) -> str:
    return f"{num_bytes / (1024 * 1024):.2f} MB"


# =============================================================================
# Actual Training Function
# =============================================================================

def run_training(args):
    """Run actual training with GRG + RSRC."""
    # Check dependencies
    try:
        import accelerate
        import peft
        import torch
        import transformers
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("Install with: pip install torch transformers accelerate peft")
        return 1

    # Section defaults for steps
    section_defaults = {
        1: {"max_samples": 8, "steps": 3},
        2: {"max_samples": 64, "steps": 20},
        3: {"max_samples": 448, "steps": 200},
    }
    if args.max_samples is None:
        args.max_samples = section_defaults[args.section]["max_samples"]
    if args.steps is None:
        args.steps = section_defaults[args.section]["steps"]

    # Build prompts
    sft_path = RSRC_PATH / "data" / "curated" / "sft.train.jsonl"
    prompts = build_training_prompts(sft_path, max_samples=args.max_samples,
                                     prompt_format=args.prompt_format)
    print(f"\n=== Training: Section {args.section} ===")
    print(f"Model: {args.model_id}")
    print(f"Device: {args.device}")
    print(f"Prompt format: {args.prompt_format}")
    print(f"LoRA: {args.use_lora} (r={args.lora_r}, alpha={args.lora_alpha})")
    print(f"Samples: {len(prompts)}")
    print(f"Steps: {args.steps}")
    print(f"LR: {args.lr}")
    print(f"Lambda SGO: {args.lambda_sgo}")
    print(f"SGO k: {args.sgo_k}")
    print(f"SGO variant: {args.sgo_variant}")
    print(f"Output: {args.output_dir}")

    # Import GRG trainer
    try:
        from lm_sgpo_trainer import LM_SGPOConfig, LM_SGPOTrainer
    except ImportError as e:
        print(f"❌ Failed to import GRG trainer: {e}")
        print("Ensure GRG is available in scripts/")
        return 1

    # Configure trainer
    config = LM_SGPOConfig(
        model_id=args.model_id,
        use_lora=args.use_lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lr=args.lr,
        lambda_sgo=args.lambda_sgo,
        rollout_batch_size=args.rollout_batch_size,
        max_tokens=args.max_tokens,
        sgo_loss_module="dual_cosine",
        sgo_dual_cosine_variant=args.sgo_variant,
        sgo_dual_cosine_k=args.sgo_k,
        sgo_dual_cosine_w_alpha=1.0,
        sgo_dual_cosine_w_coupling=0.1,
        device=args.device,
    )

    # Output dir
    out_dir = Path(args.output_dir) / f"section_{args.section}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Initialize trainer
    trainer = LM_SGPOTrainer(config)

    # Training loop
    best_loss = float("inf")
    for step in range(args.steps):
        # Cycle through prompts in batches
        idx = step % len(prompts)
        batch_prompts = prompts[idx:idx + args.rollout_batch_size]
        if len(batch_prompts) < args.rollout_batch_size:
            # Wrap around
            batch_prompts += prompts[:args.rollout_batch_size - len(batch_prompts)]

        metrics = trainer.train_step(batch_prompts)

        total_loss = metrics.get("total_loss", 0)
        ppo_loss = metrics.get("ppo_loss", 0)
        sgo_loss = metrics.get("sgo_loss", 0)
        lambda_sgo = metrics.get("steering", {}).get("lambda_sgo", config.lambda_sgo)

        print(f"Step {step+1}/{args.steps}: total={total_loss:.4f} ppo={ppo_loss:.4f} sgo={sgo_loss:.4f} λ={lambda_sgo:.4f}")

        # Save checkpoint periodically (adapter-only when LoRA is on)
        if (step + 1) % 10 == 0 or step == args.steps - 1:
            ckpt_path = out_dir / f"step_{step+1}.pt"
            fmt, size = save_checkpoint(trainer, ckpt_path, step + 1, metrics, config,
                                        include_optimizer=args.save_optimizer_state)
            print(f"  Checkpoint saved: {ckpt_path} ({fmt}, {_fmt_mb(size)})")

            if total_loss < best_loss:
                best_loss = total_loss
                best_path = out_dir / "best.pt"
                fmt, size = save_checkpoint(trainer, best_path, step + 1, metrics, config,
                                            include_optimizer=args.save_optimizer_state)
                print(f"  New best model saved: {best_path} ({fmt}, {_fmt_mb(size)})")
                adapter_dir = save_adapter_dir(trainer, out_dir / "best_adapter")
                if adapter_dir is not None:
                    print(f"  LoRA adapter exported: {adapter_dir}")

    if config.use_lora:
        adapter_dir = save_adapter_dir(trainer, out_dir / "final_adapter")
        if adapter_dir is not None:
            print(f"\nLoRA adapter exported: {adapter_dir}")
            print("Load with: PeftModel.from_pretrained(base_model, '<adapter_dir>')")

    print(f"\nTraining complete. Best loss: {best_loss:.4f}")
    print(f"Checkpoints in: {out_dir}")
    return 0


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="RSRC-GRG v0.2 Pipeline Verification")
    parser.add_argument("--section", type=int, default=1, choices=[1, 2, 3],
                        help="Data section to verify")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Override max samples")
    parser.add_argument("--steps", type=int, default=None,
                        help="Training steps (rollout+update cycles)")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-Coder-1.5B-Instruct",
                        help="HF model ID")
    parser.add_argument("--use-lora", action=argparse.BooleanOptionalAction, default=True,
                        help="Use LoRA (disable with --no-use-lora)")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--rollout-batch-size", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--lambda-sgo", type=float, default=0.1)
    parser.add_argument("--sgo-k", type=int, default=2)
    parser.add_argument("--sgo-variant", type=str, default="pure",
                        choices=["pure", "anchored"],
                        help="Dual-cosine variant: 'pure' (scale-invariant, default) "
                             "or 'anchored' (adds a magnitude hinge)")
    parser.add_argument("--prompt-format", type=str, default="cue",
                        choices=["plain", "cue"],
                        help="Prompt shape: 'cue' appends '\\n\\nAssistant:' (default); "
                             "'plain' omits it (legacy)")
    parser.add_argument("--device", type=str, default="mps",
                        choices=["mps", "cpu", "cuda"])
    parser.add_argument("--output-dir", type=str, default="artifacts/grg_rsrc_v02")
    parser.add_argument("--save-optimizer-state", action="store_true", default=False,
                        help="Include AdamW state in checkpoints (needed to resume; ~20 MB extra)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verify-grg", action="store_true",
                        help="Verify GRG loss interfaces (requires torch)")
    parser.add_argument("--verify-trainer", action="store_true",
                        help="Verify LM_SGPOTrainer interface")
    parser.add_argument("--show-config", action="store_true",
                        help="Show training configuration documentation")
    parser.add_argument("--dry-run", action="store_true",
                        help="Run data pipeline verification only")

    args = parser.parse_args()

    print("=" * 60)
    print("RSRC-GRG v0.2 Training Pipeline")
    print("=" * 60)

    # Always verify data pipeline
    success = verify_data_pipeline(args.section, args.max_samples)

    if not success:
        return 1

    if args.show_config:
        print(GRG_TRAINING_CONFIG_DOC)

    if args.verify_grg:
        verify_grg_loss_interface()

    if args.verify_trainer:
        verify_lm_sgpo_trainer_interface()

    if args.dry_run:
        print("\n✅ Dry run complete - data pipeline verified")
        print("Install torch + transformers + accelerate + peft to run actual training")
        return 0

    # If no training args provided, just show available options
    if args.steps is None:
        print("\n✅ Data pipeline verified. Use flags for more checks:")
        print("  --steps N         Run N training steps")
        print("  --verify-grg      Test GRG loss functions")
        print("  --verify-trainer  Test LM_SGPOTrainer interface")
        print("  --show-config     Show full training configuration")
        print("  --dry-run         Data pipeline only")
        return 0

    # Run actual training (requires torch + transformers)
    return run_training(args)


if __name__ == "__main__":
    sys.exit(main())