#!/usr/bin/env python3
"""
RSRC-GRG v0.2 Training Pipeline

Uses GRG's DualCosineSGOLoss and LM_SGPOTrainer on RSRC SFT data.
Sections data for pipeline verification on macOS 16GB VRAM.

Usage:
    python scripts/train_grg_rsrc.py --section 1 --max-samples 32 --steps 10
    python scripts/train_grg_rsrc.py --section 2 --max-samples 128 --steps 50
    python scripts/train_grg_rsrc.py --section 3 --max-samples 448 --steps 200  # full tool_selection
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

# Add GRG to path
GRG_PATH = Path(__file__).resolve().parent.parent.parent / "grg"
sys.path.insert(0, str(GRG_PATH / "src"))
sys.path.insert(0, str(GRG_PATH / "examples" / "grg_trainers"))

# Add RSRC to path
RSRC_PATH = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RSRC_PATH / "src"))


def build_training_prompts(
    sft_path: Path,
    task_types: list[str] = None,
    max_samples: int = None,
    include_system: bool = True,
) -> list[str]:
    """
    Build training prompts from RSRC SFT JSONL.

    For tool_selection: prompt = problem + question, target = tool call JSON
    For other types: prompt = problem + question, target = answer

    Returns list of prompt strings in chat format.
    """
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

    prompts = []
    for item in items:
        messages = item["messages"]
        # Build prompt from user + system messages (exclude assistant)
        prompt_parts = []
        for msg in messages:
            if msg["role"] == "system" and include_system:
                prompt_parts.append(f"System: {msg['content']}")
            elif msg["role"] == "user":
                prompt_parts.append(f"User: {msg['content']}")
        prompts.append("\n\n".join(prompt_parts))

    return prompts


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
    """
    Section RSRC data for progressive pipeline verification.

    Section 1: Tiny smoke test (8-32 samples, 1 epoch)
    Section 2: Medium verification (64-128 samples, few epochs)
    Section 3: Full tool_selection (448 samples, full training)
    """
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

    print(f"Section {section}: {len(items)} samples from {len([i for i in items if i['task_type'] == 'tool_selection'])} tool_selection")
    return items


def main():
    parser = argparse.ArgumentParser(description="RSRC-GRG v0.2 Training")
    parser.add_argument("--section", type=int, default=1, choices=[1, 2, 3],
                        help="Data section: 1=smoke, 2=verify, 3=full")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Override max samples for section")
    parser.add_argument("--steps", type=int, default=10,
                        help="Training steps (rollout+update cycles)")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-Coder-1.5B-Instruct",
                        help="HF model ID (use 1.5B for 16GB VRAM)")
    parser.add_argument("--use-lora", action="store_true", default=True,
                        help="Use LoRA (required for 16GB VRAM)")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--rollout-batch-size", type=int, default=2,
                        help="Prompts per rollout (small for 16GB)")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--lambda-sgo", type=float, default=0.1)
    parser.add_argument("--sgo-k", type=int, default=2)
    parser.add_argument("--output-dir", type=str, default="artifacts/grg_rsrc_v02",
                        help="Output directory for checkpoints")
    parser.add_argument("--device", type=str, default="mps",
                        choices=["mps", "cpu", "cuda"],
                        help="Device for training")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true",
                        help="Build prompts and verify pipeline without training")
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    # Section defaults
    section_defaults = {
        1: {"max_samples": 8, "steps": 3},
        2: {"max_samples": 64, "steps": 20},
        3: {"max_samples": 448, "steps": 200},
    }
    if args.max_samples is None:
        args.max_samples = section_defaults[args.section]["max_samples"]
    if args.steps == 10 and args.section != 1:  # default not overridden
        args.steps = section_defaults[args.section]["steps"]

    sft_path = RSRC_PATH / "data" / "curated" / "sft.train.jsonl"
    if not sft_path.exists():
        print(f"SFT train file not found: {sft_path}")
        return 1

    # Section the data
    items = section_data(sft_path, args.section, args.max_samples)
    if not items:
        print("No items found for training")
        return 1

    # Build prompts
    prompts = build_training_prompts(sft_path, max_samples=args.max_samples)
    print(f"Built {len(prompts)} training prompts")

    if args.dry_run:
        print("=== DRY RUN - Sample Prompts ===")
        for i, prompt in enumerate(prompts[:3]):
            print(f"\n--- Prompt {i+1} ---")
            print(prompt[:500])
            if len(prompt) > 500:
                print("... (truncated)")
        print("\nPipeline verification passed. Run without --dry-run to train.")
        return 0

    # Import GRG trainer
    try:
        from lm_sgpo_trainer import LM_SGPOConfig, LM_SGPOTrainer
    except ImportError as e:
        print(f"Failed to import GRG trainer: {e}")
        print("Ensure GRG is installed: pip install -e ../grg")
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
        sgo_dual_cosine_k=args.sgo_k,
        device=args.device,
    )

    # Output dir
    out_dir = Path(args.output_dir) / f"section_{args.section}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== RSRC-GRG v0.2 Section {args.section} Training ===")
    print(f"Model: {args.model_id}")
    print(f"Device: {args.device}")
    print(f"LoRA: {args.use_lora} (r={args.lora_r}, alpha={args.lora_alpha})")
    print(f"Samples: {len(prompts)}")
    print(f"Steps: {args.steps}")
    print(f"LR: {args.lr}")
    print(f"Lambda SGO: {args.lambda_sgo}")
    print(f"SGO k: {args.sgo_k}")
    print(f"Output: {out_dir}")

    # Initialize trainer
    trainer = LM_SGPOTrainer(config)

    # Training loop
    best_loss = float("inf")
    for step in range(args.steps):
        # Cycle through prompts in batches
        batch_prompts = prompts[step % len(prompts) : (step % len(prompts)) + args.rollout_batch_size]
        if len(batch_prompts) < args.rollout_batch_size:
            # Wrap around
            batch_prompts += prompts[:args.rollout_batch_size - len(batch_prompts)]

        metrics = trainer.train_step(batch_prompts)

        total_loss = metrics.get("total_loss", 0)
        ppo_loss = metrics.get("ppo_loss", 0)
        sgo_loss = metrics.get("sgo_loss", 0)
        lambda_sgo = metrics.get("steering", {}).get("lambda_sgo", config.lambda_sgo)

        print(f"Step {step+1}/{args.steps}: total={total_loss:.4f} ppo={ppo_loss:.4f} sgo={sgo_loss:.4f} λ={lambda_sgo:.4f}")

        # Save checkpoint periodically
        if (step + 1) % 10 == 0 or step == args.steps - 1:
            ckpt_path = out_dir / f"step_{step+1}.pt"
            torch.save({
                "step": step + 1,
                "model_state": trainer.model.state_dict(),
                "optimizer_state": trainer.optimizer.state_dict(),
                "config": config.__dict__,
                "metrics": metrics,
            }, ckpt_path)
            print(f"  Checkpoint saved: {ckpt_path}")

            if total_loss < best_loss:
                best_loss = total_loss
                best_path = out_dir / "best.pt"
                torch.save({
                    "step": step + 1,
                    "model_state": trainer.model.state_dict(),
                    "optimizer_state": trainer.optimizer.state_dict(),
                    "config": config.__dict__,
                    "metrics": metrics,
                }, best_path)
                print(f"  New best model saved: {best_path}")

    print(f"\nTraining complete. Best loss: {best_loss:.4f}")
    print(f"Checkpoints in: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())