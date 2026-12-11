#!/usr/bin/env python3
"""Supervised fine-tuning (SFT) for RSRC tool selection, with optional GRG/SGO.

This is the missing counterpart to ``train_grg_rsrc_v02.py``: that trainer uses
PPO with a self-certainty reward and never sees the reference assistant target,
so it cannot learn the tool-call schema. This script does masked cross-entropy
on the assistant target, and can optionally add the GRG Dual-Cosine structural
penalty as a regularizer:

    loss = CE(target tokens) + lambda_sgo * SGO(token outcomes)

Usage (small Mac-friendly run):

    .venv/bin/python scripts/sft_grg_rsrc.py \
        --model-id Qwen/Qwen2.5-Coder-1.5B-Instruct \
        --epochs 3 --lr 2e-4 --batch-size 1 --grad-accum 16 \
        --lora-r 16 --lora-alpha 32 --device mps \
        --output-dir artifacts/sft_grg_rsrc

Add ``--lambda-sgo 0.1`` to enable the GRG regularizer.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from rsrc_prompts import build_chat_prompt, build_prompt_text  # noqa: E402

REPO_ROOT = SCRIPTS_DIR.parent
DEFAULT_TRAIN = REPO_ROOT / "data" / "curated" / "sft.train.jsonl"
DEFAULT_VAL = REPO_ROOT / "data" / "curated" / "sft.validation.jsonl"

DEFAULT_LORA_TARGETS = "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_items(path: Path, task_types: list[str], max_samples: int | None) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if item.get("task_type") in task_types:
                items.append(item)
            if max_samples is not None and len(items) >= max_samples:
                break
    return items


def extract_target(item: dict[str, Any]) -> str:
    for msg in item["messages"]:
        if msg["role"] == "assistant" and msg["content"].strip().startswith("{"):
            return msg["content"].strip()
    return ""


def build_example(
    tokenizer,
    item: dict[str, Any],
    prompt_format: str,
    max_length: int,
) -> dict[str, list[int]] | None:
    """Return input_ids + labels with prompt tokens masked (-100)."""
    target = extract_target(item)
    if not target:
        return None

    if prompt_format == "chat":
        prompt_text = build_chat_prompt(tokenizer, item)
    else:
        prompt_text = build_prompt_text(item, prompt_format=prompt_format)

    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(target, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]

    # Keep the answer intact; trim the prompt from the left if needed.
    budget = max_length - len(answer_ids)
    if budget < 1:
        return None
    prompt_ids = prompt_ids[-budget:]

    input_ids = prompt_ids + answer_ids
    labels = [-100] * len(prompt_ids) + answer_ids
    return {"input_ids": input_ids, "labels": labels}


def collate(batch: list[dict[str, list[int]]], pad_id: int):
    import torch

    max_len = max(len(ex["input_ids"]) for ex in batch)
    input_ids, labels, attention = [], [], []
    for ex in batch:
        pad = max_len - len(ex["input_ids"])
        input_ids.append(ex["input_ids"] + [pad_id] * pad)
        labels.append(ex["labels"] + [-100] * pad)
        attention.append([1] * len(ex["input_ids"]) + [0] * pad)
    return (
        torch.tensor(input_ids, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
        torch.tensor(attention, dtype=torch.long),
    )


# ---------------------------------------------------------------------------
# Evaluation (teacher forced)
# ---------------------------------------------------------------------------

def evaluate(model, examples: list[dict[str, list[int]]], pad_id: int, device: str) -> tuple[float, float]:
    import torch

    if not examples:
        return float("nan"), float("nan")
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    correct = 0
    with torch.no_grad():
        for ex in examples:
            input_ids, labels, attention = collate([ex], pad_id)
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            attention = attention.to(device)
            out = model(input_ids=input_ids, attention_mask=attention, labels=labels)
            n = int((labels[:, 1:] != -100).sum().item())
            total_loss += float(out.loss.item()) * n
            total_tokens += n
            # Causal shift: position i predicts token i+1.
            preds = out.logits[:, :-1].argmax(dim=-1)
            tgt = labels[:, 1:]
            mask = tgt != -100
            correct += int(((preds == tgt) & mask).sum().item())
    model.train()
    denom = max(total_tokens, 1)
    return total_loss / denom, correct / denom


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------

def save_adapter(model, directory: Path) -> Path:

    directory.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(directory)
    return directory


def save_adapter_pt(model, path: Path, extra: dict[str, Any]) -> int:
    import torch
    from peft import get_peft_model_state_dict

    payload = {"adapter_state": get_peft_model_state_dict(model), "checkpoint_format": "lora_adapter"}
    payload.update(extra)
    torch.save(payload, path)
    return path.stat().st_size


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="SFT (+ optional GRG) for RSRC tool selection")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--train-file", type=str, default=str(DEFAULT_TRAIN))
    parser.add_argument("--val-file", type=str, default=str(DEFAULT_VAL))
    parser.add_argument("--task-types", type=str, default="tool_selection")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--prompt-format", type=str, default="chat", choices=["chat", "cue", "plain"])
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lora-targets", type=str, default=DEFAULT_LORA_TARGETS)
    parser.add_argument("--grad-checkpoint", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lambda-sgo", type=float, default=0.0,
                        help="Weight for the GRG structural penalty (0 disables it)")
    parser.add_argument("--sgo-variant", type=str, default="pure", choices=["pure", "anchored"])
    parser.add_argument("--sgo-k", type=int, default=2)
    parser.add_argument("--eval-samples", type=int, default=32)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cuda", "cpu"])
    parser.add_argument("--output-dir", type=str, default="artifacts/sft_grg_rsrc")
    args = parser.parse_args()

    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    if device == "mps" and not torch.backends.mps.is_available():
        print("Requested MPS but it is unavailable")
        return 1
    if device == "cuda" and not torch.cuda.is_available():
        print("Requested CUDA but it is unavailable")
        return 1

    task_types = [t.strip() for t in args.task_types.split(",") if t.strip()]
    train_items = load_items(Path(args.train_file), task_types, args.max_samples)
    val_items = load_items(Path(args.val_file), task_types, args.eval_samples)
    if not train_items:
        print(f"No training items found in {args.train_file}")
        return 1

    print(f"Device: {device}")
    print(f"Train items: {len(train_items)} | Val items: {len(val_items)}")
    print(f"Prompt format: {args.prompt_format}")
    print(f"SGO: lambda_sgo={args.lambda_sgo} variant={args.sgo_variant} k={args.sgo_k}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.bfloat16)
    if args.grad_checkpoint:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    model.config.use_cache = False

    target_modules = [t.strip() for t in args.lora_targets.split(",") if t.strip()]
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    model.to(device)
    model.train()

    train_examples = [build_example(tokenizer, it, args.prompt_format, args.max_length) for it in train_items]
    train_examples = [ex for ex in train_examples if ex is not None]
    val_examples = [build_example(tokenizer, it, args.prompt_format, args.max_length) for it in val_items]
    val_examples = [ex for ex in val_examples if ex is not None]
    if not train_examples:
        print("No usable training examples after tokenization")
        return 1

    sgo_loss_fn = None
    if args.lambda_sgo > 0:
        from torch_loss import TorchSGOLoss

        sgo_loss_fn = TorchSGOLoss(
            lambda_sgo=args.lambda_sgo,
            loss_module="dual_cosine",
            dual_cosine_k=args.sgo_k,
            dual_cosine_variant=args.sgo_variant,
        ).to(device)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)

    steps_per_epoch = math.ceil(len(train_examples) / (args.batch_size * args.grad_accum))
    total_steps = int(math.ceil(steps_per_epoch * args.epochs))
    if args.max_steps is not None:
        total_steps = min(total_steps, args.max_steps)
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Total optimizer steps: {total_steps} (warmup {warmup_steps})")
    best_val = float("inf")
    global_step = 0
    micro_step = 0
    running_loss = 0.0
    running_ce = 0.0
    running_acc = 0.0
    running_tokens = 0
    optimizer.zero_grad(set_to_none=True)

    while global_step < total_steps:
        random.shuffle(train_examples)
        for b in range(0, len(train_examples), args.batch_size):
            batch = train_examples[b:b + args.batch_size]
            input_ids, labels, attention = collate(batch, tokenizer.pad_token_id)
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            attention = attention.to(device)

            out = model(input_ids=input_ids, attention_mask=attention, labels=labels)
            ce_loss = out.loss

            sgo_term = 0.0
            if sgo_loss_fn is not None:
                with torch.no_grad():
                    # Causal shift: position i predicts token i+1.
                    preds = out.logits[:, :-1].argmax(dim=-1)
                    tgt_tokens = labels[:, 1:]
                    mask = tgt_tokens != -100
                    outcomes = torch.where(
                        (preds == tgt_tokens) & mask,
                        torch.ones_like(tgt_tokens, dtype=torch.float32),
                        -torch.ones_like(tgt_tokens, dtype=torch.float32),
                    )
                    outcomes = outcomes[mask]
                if outcomes.numel() >= args.sgo_k:
                    loss = sgo_loss_fn(outcomes, base_loss=ce_loss)
                    sgo_term = float((loss - ce_loss).detach().item())
                else:
                    loss = ce_loss
            else:
                loss = ce_loss

            (loss / args.grad_accum).backward()

            with torch.no_grad():
                preds = out.logits[:, :-1].argmax(dim=-1)
                tgt_tokens = labels[:, 1:]
                mask = tgt_tokens != -100
                n = int(mask.sum().item())
                acc = float(((preds == tgt_tokens) & mask).sum().item()) / max(n, 1)
            running_loss += float(loss.item())
            running_ce += float(ce_loss.item())
            running_acc += acc
            running_tokens += 1
            micro_step += 1

            if micro_step % args.grad_accum == 0:
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % args.log_every == 0 or global_step == 1:
                    print(
                        f"step {global_step}/{total_steps} "
                        f"loss={running_loss / running_tokens:.4f} "
                        f"ce={running_ce / running_tokens:.4f} "
                        f"sgo={sgo_term:+.4f} "
                        f"tok_acc={running_acc / running_tokens:.3f} "
                        f"lr={scheduler.get_last_lr()[0]:.2e}"
                    )
                    running_loss = running_ce = running_acc = 0.0
                    running_tokens = 0

                if global_step % 100 == 0:
                    val_loss, val_acc = evaluate(model, val_examples, tokenizer.pad_token_id, device)
                    print(f"  val loss={val_loss:.4f} tok_acc={val_acc:.3f}")
                    if val_loss < best_val:
                        best_val = val_loss
                        save_adapter(model, out_dir / "best_adapter")
                        print(f"  new best -> {out_dir / 'best_adapter'}")

                if global_step >= total_steps:
                    break
            if global_step >= total_steps:
                break

    # Flush partial accumulation
    if micro_step % args.grad_accum != 0:
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

    val_loss, val_acc = evaluate(model, val_examples, tokenizer.pad_token_id, device)
    print(f"\nFinal val loss={val_loss:.4f} tok_acc={val_acc:.3f}")

    final_dir = save_adapter(model, out_dir / "final_adapter")
    size = save_adapter_pt(model, out_dir / "final_adapter.pt", {
        "step": global_step,
        "val_loss": val_loss,
        "val_tok_acc": val_acc,
        "config": vars(args),
    })
    print(f"Adapter exported: {final_dir}")
    print(f"Adapter state: {out_dir / 'final_adapter.pt'} ({size / (1024 * 1024):.2f} MB)")
    if best_val < float("inf"):
        print(f"Best adapter: {out_dir / 'best_adapter'}")
    print("\nScore with:")
    print("  .venv/bin/python scripts/eval_adapter_section1.py "
          f"--adapter-dir {final_dir} --split test --max-samples 32 --prompt-format {args.prompt_format}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
