# Section 1 Training Notes — Adapter Checkpoints & Diagnostics

Operational notes from bringing `scripts/train_grg_rsrc_v02.py` (Section 1,
Qwen2.5-Coder-1.5B + LoRA on Apple MPS) from "crashes on launch" to a clean run,
plus the follow-up refactor to adapter-only checkpoints and an explicit
dual-cosine loss variant.

All paths are repository-relative.

---

## 1. Environment at time of writing

| Component | Version |
| --- | --- |
| Python | 3.11 |
| torch | 2.11.0 |
| transformers | 5.27.0 |
| peft | 0.22.0 |
| accelerate | 1.16.0 |
| Device | Apple Silicon MPS (`--device mps`) |
| Model | `Qwen/Qwen2.5-Coder-1.5B-Instruct` |
| LoRA | `r=16`, `alpha=32`, `q_proj`, `v_proj` |

Invocation under test:

```bash
.venv/bin/python scripts/train_grg_rsrc_v02.py --section 1 --steps 3 \
    --model-id Qwen/Qwen2.5-Coder-1.5B-Instruct \
    --use-lora --lora-r 16 --lora-alpha 32 \
    --lr 1e-5 --device mps --output-dir artifacts/grg_rsrc_v02
```

The data pipeline itself (Section 1 split verification) was healthy throughout:
8 samples, 8/8 extractable tool calls, splits of 1184/140/140. Every failure
below was in the torch/trainer layer, not in data.

---

## 2. Bug 1 — local package shadowed PyTorch

### Symptom

```
⚠️  GRG torch modules not available: No module named 'torch.nn'
⚠️  LM_SGPOTrainer not available: No module named 'torch.nn'
...
❌ Missing dependency: No module named 'torch.nn'
Install with: pip install torch transformers accelerate peft
```

PyTorch was installed and importing fine in a plain interpreter
(`torch.__version__ == 2.11.0`, `hasattr(torch, "nn") is True`), so the
"install torch" hint was misleading.

### Root cause

[`scripts/train_grg_rsrc_v02.py`](../scripts/train_grg_rsrc_v02.py) did:

```python
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR / "grg"))
```

`scripts/grg/torch/` is a real package (differentiable SGO modules). Putting
`scripts/grg` first on `sys.path` made `import torch` resolve to that local
directory instead of site-packages, so `torch.nn` did not exist.

### Fix

Removed the `SCRIPTS_DIR / "grg"` entry. GRG modules are imported through their
package name (`grg.torch.*`) from `scripts/`, so nothing else needed the extra
path entry. A comment was left in place so the line is not reintroduced.

### Lesson

Never add a directory containing a package named like a top-level dependency to
`sys.path`. Prefer fully-qualified package imports over path hacks.

---

## 3. Bug 2 — `LM_SGPOConfig` rejected `device`

### Symptom

```
TypeError: LM_SGPOConfig.__init__() got an unexpected keyword argument 'device'
```

at `config = LM_SGPOConfig(..., device=args.device)`.

### Root cause

[`scripts/lm_sgpo_trainer.py`](../scripts/lm_sgpo_trainer.py) auto-detected the
device inside `LM_SGPOTrainer.__init__` and the dataclass had no `device` field,
but both `scripts/train_grg_rsrc_v02.py` and `scripts/train_grg_rsrc.py` pass
`device=`.

### Fix

- Added `device: str = "auto"` to `LM_SGPOConfig` (`"auto" | "mps" | "cuda" | "cpu"`).
- The trainer now honours the request and fails loudly when unavailable:

```python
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
```

This also fixes the same latent `TypeError` in the v1 script
[`scripts/train_grg_rsrc.py`](../scripts/train_grg_rsrc.py).

---

## 4. Bug 3 — Metal hard crash on log-prob gather

### Symptom

Process aborts with no Python traceback:

```
failed assertion `[MPSTemporaryNDArray initWithDevice:descriptor:] Error:
total bytes of NDArray > 2**32'
```

after `Loading weights: 100%`, inside `generate_rollout`, immediately after the
first `torch.multinomial`.

### Root cause

`torch.gather` over the Qwen vocabulary (151,936 tokens, bf16) is broken on this
MPS/torch 2.11 combination: the Metal temporary is sized past the 2^32-byte
limit. Minimal repro:

```python
lp = torch.randn(1, 151936, device="mps", dtype=torch.bfloat16)
idx = torch.tensor([[39677]], device="mps", dtype=torch.int64)
lp.gather(-1, idx)   # hard Metal assertion
```

Isolation results:

| Operation | Vocab 1,000 | Vocab 100,000 | Vocab 151,936 |
| --- | --- | --- | --- |
| `Tensor.gather` (bf16, MPS) | OK | crash | crash |
| `Tensor.float().gather` | — | crash | crash |
| advanced indexing `x[rows, idx]` (2-D) | OK | OK | OK |
| `torch.index_select` | OK | OK | OK |
| `logprob.cpu().gather(...)` | OK | OK | OK |

This is a large-vocabulary MPS limitation, not an out-of-memory condition in our
allocations (a 1×V bf16 tensor is ~0.3 MB).

### Fix

Added `LM_SGPOTrainer._gather_token_logprobs`, which uses advanced indexing on
MPS (keeps the autograd graph; no CPU round trip) and falls back to `gather`
elsewhere:

```python
@staticmethod
def _gather_token_logprobs(logprobs, tokens):
    tokens = tokens.long()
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
```

Two call sites were replaced:

- rollout: `token_logprob = self._gather_token_logprobs(logprobs, next_token_clamped)`
- PPO update: `action_logprobs = self._gather_token_logprobs(logprobs_all, actions)`

### Lesson

Any `gather`/`index_select` over vocab-sized tensors must be treated as
MPS-hostile. Prefer advanced indexing when vocab is large; verify with a small
isolated script before assuming the trainer logic is wrong, because a Metal
assertion kills the process before Python can raise.

---

## 5. Bug 4 — logprob shape bug inflated PPO loss

### Symptom

Training ran, but losses exploded and were nonsensical:

```
Step 1/3: total=272581.7422 ppo=272541.2812 sgo=0.0312 λ=0.0100
Step 2/3: total=71.3737     ppo=32.5584     sgo=0.0033 λ=0.0100
Step 3/3: total=1998.3931   ppo=1964.5131   sgo=0.0027 λ=0.0100
```

A freshly initialised policy cannot produce a PPO loss of `2.7e5`; ratios were
reaching `278.0` on the first epoch, where old and new policy are the same
weights.

### Root cause

Stored rollout logprobs had shape `(T, 1)` instead of `(T,)`. In `update()`:

```python
new_logprobs - all_logprobs_old
# (T,) - (T, 1)  ->  broadcasts to (T, T)
```

Every token was compared against every other token, producing an outer
difference matrix, then `exp()` turned it into a ratio matrix, then `.mean()`
produced the huge loss. `ratios` were also clipped to `[1e-8, 1e8]`, which hid
the magnitude instead of catching it.

The cause of the `(T, 1)` shape was the new gather helper returning the token
shape it received (`(1, 1)` per step) rather than a scalar per step.

### Fix

1. Gather helper now normalises a trailing singleton dimension before
   gathering, so per-step results are `(1,)` and concatenated buffers are `(T,)`.
2. Defensive flattening of all rollout buffers in `update()`:

```python
all_action_tokens  = torch.cat([...]).long().reshape(-1).to(self.device)
all_logprobs_old   = torch.cat([...]).reshape(-1).to(self.device)
all_advantages     = torch.cat([...]).reshape(-1).to(self.device)
all_returns        = torch.cat([...]).reshape(-1).to(self.device)
```

### Verification

Comparing stored vs recomputed logprobs for the same sequence now yields
`diff == 0.0` and all ratios `== 1.0` on the first epoch.

### Lesson

Shape bugs in RL trainers are silent: broadcasting is legal and produces
plausible-looking numbers. Assert `old_logprobs.shape == new_logprobs.shape`
(or flatten deliberately) when wiring PPO-style updates.

---

## 6. Adapter-only checkpoints

### Before

Each checkpoint saved `trainer.model.state_dict()`, i.e. the full 1.5B base
model, so `best.pt` and `step_*.pt` were **2.9 GB each**.

### After

[`scripts/train_grg_rsrc_v02.py`](../scripts/train_grg_rsrc_v02.py) now has:

- `adapter_state_dict(trainer)` — `peft.get_peft_model_state_dict()` on
  `trainer.model.base_model`, i.e. LoRA weights only.
- `save_checkpoint(trainer, path, step, metrics, config, include_optimizer=False)`
  — writes `adapter_state`, `step`, `config`, `metrics`,
  `checkpoint_format="lora_adapter"`.
- `save_adapter_dir(trainer, directory)` — writes a portable PEFT directory
  (`adapter_config.json`, `adapter_model.safetensors`, `README.md`).

Optimizer state is opt-in with `--save-optimizer-state` because AdamW moments
(2.57M params × 2 states × fp32) roughly triple the file size and are only
needed to resume.

Without LoRA, behaviour is unchanged: `model_state` is saved and
`checkpoint_format="full_model"`.

### Layout after a Section 1 run

```
artifacts/grg_rsrc_v02/section_1/
├── best.pt              # 8.3 MB  adapter weights + config + metrics
├── step_1.pt            # 8.3 MB  same payload for the last step
├── best_adapter/        # PEFT dir exported when a new best is found
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   └── README.md
└── final_adapter/       # PEFT dir exported at the end of training
    ├── adapter_config.json
    ├── adapter_model.safetensors
    └── README.md
```

Payload sanity check:

```
keys: ['adapter_state', 'checkpoint_format', 'config', 'metrics', 'step']
adapter tensors: 112  params: 2,179,072
checkpoint_format: lora_adapter   variant: pure
```

Load the adapter:

```python
from peft import PeftModel
model = PeftModel.from_pretrained(base_model, "artifacts/grg_rsrc_v02/section_1/final_adapter")
```

`PeftConfig.from_pretrained` on the exported dir reports
`LoraConfig r=16 alpha=32 targets={q_proj, v_proj}`.

### Size comparison

| Artifact | Full-model save | Adapter-only save |
| --- | --- | --- |
| `best.pt` / `step_*.pt` | ~2.9 GB | 8.3 MB |
| Optimizer included | — | ~28 MB (opt-in) |
| Adapter directory | — | 8.3 MB |

---

## 7. Dual-cosine variant: pure is the default

### Clarification

Training already used the **pure** `DualCosineSGOLoss`
(scale-invariant; `k=2`, `p=1.1`, `w_alpha=1.0`, `w_coupling=0.1`,
`ideal_alpha=-1.0`). `AnchoredDualCosineSGOLoss` only appeared in the module
docstring and in the loss-interface verification example, so no hinge term was
ever added during training. The previous documentation was ambiguous about this.

### Change

The variant is now selectable and explicit:

- `TorchSGOLoss(dual_cosine_variant="pure" | "anchored")` in
  [`scripts/torch_loss.py`](../scripts/torch_loss.py) and the package copy
  [`scripts/grg/torch/loss.py`](../scripts/grg/torch/loss.py). Unknown values
  raise `ValueError`.
- `LM_SGPOConfig.sgo_dual_cosine_variant` defaults to `"pure"`.
- CLI: `--sgo-variant {pure,anchored}` (default `pure`), echoed in the run
  header as `SGO variant: pure`.
- The anchored option keeps the magnitude hinge behind
  `margin=0.0`, `w_hinge=1.0` for anyone who wants the dead-zone fix, but it is
  not the default and is documented as deliberately breaking scale invariance.

### Selection sanity check

```text
pure -> DualCosineSGOLoss
anchored -> AnchoredDualCosineSGOLoss
default -> DualCosineSGOLoss
bad variant rejected: Unknown dual_cosine_variant 'bogus' (expected 'pure' or 'anchored')
```

---

## 8. Which loss dominates

A healthy early run looks like:

```
Step 1/1: total=52.2448 ppo=0.0009 sgo=0.0577 λ=0.0100
```

- `ppo` near zero is expected on the first epoch: old and new policy are the
  same weights, so ratios are 1.
- `total` in the tens is the **value-loss warm-up**, not divergence. The value
  head starts randomly initialised while GAE returns are order 10–40, so
  `0.5 * mse(new_values, returns)` dominates. It shrinks as the critic fits.
- `sgo` in the report is `sgo_loss - base_loss`, i.e. the structural penalty
  contribution only.
- `λ` sits at the `GRGController` floor (`0.01`) while `alpha` health reads
  critical. If that is not intended, revisit the `lm_rl` profile thresholds in
  [`scripts/torch_controller.py`](../scripts/torch_controller.py).

Do not treat `total` in the tens as a regression. Do treat PPO loss in the
thousands as a bug (see §5).

---

## 9. Reproduction checklist for a fresh machine

```bash
# 1. Dependencies
.venv/bin/pip install torch transformers accelerate peft

# 2. Dry verification (no torch needed): data pipeline only
.venv/bin/python scripts/train_grg_rsrc_v02.py --section 1

# 3. One smoke step, adapters only
.venv/bin/python scripts/train_grg_rsrc_v02.py --section 1 --steps 1 \
    --model-id Qwen/Qwen2.5-Coder-1.5B-Instruct \
    --use-lora --lora-r 16 --lora-alpha 32 \
    --lr 1e-5 --device mps --output-dir artifacts/grg_rsrc_v02

# 4. Confirm adapter sizes (~8 MB, not GB)
ls -lh artifacts/grg_rsrc_v02/section_1/ artifacts/grg_rsrc_v02/section_1/final_adapter/
```

Expected header lines: `SGO variant: pure`,
`Checkpoint saved: ... (lora_adapter, 8.34 MB)`.

---

## 10. Open items / known warnings

- `transformers` prints `` `torch_dtype` is deprecated! Use `dtype` instead. ``
  in `LM_SGPOTrainer.__init__`. Harmless today; switch `torch_dtype=` to
  `dtype=` when bumping transformers.
- Rollout recomputes a full forward per generated token with no KV cache, so
  each step is O(max_tokens) full-prefix passes. Fine for 3 steps; cache it
  before long Section 3 runs (200 steps, `max_tokens=128`).
- `model_old.load_state_dict(self.model.state_dict())` copies the full adapter
  each step. Correct but wasteful at scale; a buffer swap would do.
- `HF_TOKEN` is unset, so runs log `You are sending unauthenticated requests to
  the HF Hub` around model/metadata lookups (visible near adapter export). Set a
  token to raise rate limits.
- `scripts/` is currently untracked in git; the fixes in this document live
  only in the working tree until staged.

---

## 11. Held-out inference with the exported adapter

### Tooling

[`scripts/rsrc_prompts.py`](../scripts/rsrc_prompts.py) is the single source of
prompt construction for training and evaluation, so the two cannot drift.
Formats:

| `--prompt-format` | Prompt shape |
| --- | --- |
| `cue` (default, training + eval) | `System: ...\n\nUser: ...\n\nAssistant:` |
| `plain` (legacy) | `System: ...\n\nUser: ...` |
| `chat` (eval only) | Qwen chat template with `add_generation_prompt=True` |

[`scripts/eval_adapter_section1.py`](../scripts/eval_adapter_section1.py) loads
the base model + PEFT adapter, builds prompts with the shared helper, generates
greedily, and scores each output against the held-out assistant target
(`valid_json`, `action_match`, `args_exact`). `--no-adapter` scores the base
model as a baseline.

```bash
# Matches training defaults (cue)
.venv/bin/python scripts/eval_adapter_section1.py \
    --split test --max-samples 6 --device mps --max-new-tokens 288 \
    --json-out artifacts/eval_section1_adapter.json

# Legacy adapter trained before the cue change
.venv/bin/python scripts/eval_adapter_section1.py --prompt-format plain ...
```

### `model.generate` is unusable on this stack

`model.generate(...)` hard-asserts in Metal on the same 151936-vocab MPS issue
as §4, even with `use_cache=False` and `do_sample=False`. The script therefore
uses a manual greedy loop (`greedy_decode`): forward pass, `argmax`, append,
stop on EOS or when the first JSON object closes. That path is stable and is the
same primitive used in `generate_rollout`.

### Results on 6 unseen test samples (52 available, `--prompt-format plain`)

| Run | valid_json | action_match | args_exact |
| --- | --- | --- | --- |
| Adapter (`final_adapter`, 1 training step) | 0/6 | 0/6 | 0/6 |
| Base model, no adapter | 0/6 | 0/6 | 0/6 |

Outputs were near-identical between the two runs (3/6 byte-identical, the rest
diverged mid-generation), which is expected: the exported adapter came from the
1-step checkpoint-size smoke test, not real training. The model emits prose
("The next tool call should be based on the observations...") rather than the
JSON tool call.

A 1-sample smoke check with `--prompt-format cue` (96 new tokens) changed the
output shape from generic prose to a described tool call
("The next Rosolver tool call is `formulate`...") but still produced no valid
JSON — consistent with an untrained adapter, and the earlier adapter was itself
trained on `plain` prompts.

### Why, and what to change before judging quality

1. **Adapter has effectively no training.** Section 1 defaults to 8 samples and
   3 steps; the exported checkpoint used here had **1 step**. Zero-shot tool
   selection was never going to transfer.
2. **Prompt format had no assistant turn.** The old training prompts were raw
   `System: ... \n\n User: ...`, so an instruct model continues prose. Training
   and evaluation now default to `cue` (`\n\nAssistant:`). Adapters trained
   before this change should be evaluated with `--prompt-format plain` for a
   like-for-like comparison.
3. **Targets are long** (95–273 tokens) with nested `arguments`; they need
   enough supervised steps to be learned.

Run a real schedule before evaluating, e.g. Section 3 defaults
(`--section 3 --steps 200 --rollout-batch-size 2 --max-tokens 128`), then rerun
the script against the new adapter. Training and eval prompt shapes now match by
construction.

Artifacts from this check: `artifacts/eval_section1_adapter.json` and
`artifacts/eval_section1_base.json` (per-sample generations and scores).

---

## 12. Supervised fine-tuning (the fix that works)

The RL trainer cannot learn tool selection because it never consumes the
reference target (§11). [`scripts/sft_grg_rsrc.py`](../scripts/sft_grg_rsrc.py)
adds the missing supervised stage: masked cross-entropy on the assistant answer
with the prompt tokens masked to `-100`, plus an optional GRG Dual-Cosine
penalty:

```
loss = CE(answer tokens) + lambda_sgo * DualCosine(outcomes)
```

`outcomes` are per-token `+1`/`-1` correctness signals (causally shifted:
position `i` predicts token `i+1`).

### Minimal training command

```bash
.venv/bin/python scripts/sft_grg_rsrc.py \
    --model-id Qwen/Qwen2.5-Coder-1.5B-Instruct \
    --prompt-format chat \
    --epochs 3 --lr 2e-4 --batch-size 1 --grad-accum 16 \
    --lora-r 16 --lora-alpha 32 --device mps \
    --output-dir artifacts/sft_grg_rsrc

# optional GRG regularizer
.venv/bin/python scripts/sft_grg_rsrc.py ... --lambda-sgo 0.1 --sgo-variant pure
```

Defaults: chat template (train and eval now share
[`scripts/rsrc_prompts.py`](../scripts/rsrc_prompts.py)), LoRA on all linear
projections (`q,k,v,o,gate,up,down`), bf16, gradient checkpointing, cosine
schedule with 3% warmup, teacher-forced validation on `sft.validation.jsonl`,
adapter-only checkpoints (`best_adapter/`, `final_adapter/`,
`final_adapter.pt`).

### Validation run actually executed

30 optimizer steps, 128 training items, 4 gradient accumulation steps
(~2 minutes on MPS):

```
step 1/30  loss=0.9689  tok_acc=0.807
step 10/30 loss=0.4901  tok_acc=0.879
step 20/30 loss=0.2286  tok_acc=0.931
step 30/30 loss=0.1425  tok_acc=0.956
Final val loss=0.1707  tok_acc=0.939
```

Held-out evaluation on the same 3 test samples that scored 0/3 before
(`--prompt-format chat`, adapter from this run):

| Metric | Before (RL adapter) | After (30-step SFT) |
| --- | --- | --- |
| valid_json | 0/3 | **3/3** |
| action_match | 0/3 | **3/3** |
| args_exact | 0/3 | **3/3** |
| action_accuracy | 0.000 | **1.000** |
| macro_f1 | 0.000 | **1.000** |

Generated JSON is well-formed, e.g.:

```json
{"action": "dimensional_analysis",
 "arguments": {"dims": {"A": "1/s", "Ea": "J/mol", "R": "J/(mol*K)",
                        "T": "K", "k": "1/s"},
               "equation": "k = A*exp(-Ea/(R*T))"}}
```

The model occasionally emits an extra top-level key (e.g. `"tool"`); scoring
compares `action` and `arguments`, so that does not affect the metrics.

### Evaluation metrics

[`scripts/eval_adapter_section1.py`](../scripts/eval_adapter_section1.py) now
reports per-action precision/recall/F1, macro F1, action accuracy, and counts
unknown/hallucinated actions, in addition to `valid_json` / `action_match` /
`args_exact`. These are included in `--json-out` under `action_metrics`.

### Notes

- Adapter size grows from ~8 MB to ~71 MB because SFT targets all seven linear
  projections instead of only `q_proj`/`v_proj`. That is the intended quality
  trade-off; use `--lora-targets` to shrink it.
- A 30-step/128-sample run already transfers on this 8-class task. For a
  production adapter use the full `tool_selection` train split (448 items) and
  ~3 epochs (~84 optimizer steps at `grad-accum 16`), then evaluate on the full
  52-item test split and the 52-item validation split. The 1184 total sample
  count includes all task types; only 448 are `tool_selection`.
- Keep `model.generate` out of the loop on this MPS stack (§11); use the
  script's manual greedy decoder.

---

## 13. Research plan: treat RSRC as a benchmark first, then train

This section records the programme this work is part of, the experiment matrix,
and — at the bottom — the results tables. **All future Section 1 results go in
§13.6 of this file.**

### 13.0 Purpose change

Historically the RSRC SFT corpus was treated as training data by default. The
intended use is the reverse:

1. **Evaluation first.** Measure how well existing, untrained LLMs operate
   Rosolver: tool selection, argument construction, and multi-step orchestration.
2. **Fine-tuning second.** Use the observed failure patterns to decide what to
   train, not the other way round.
3. **Research question.** Does specialised training beat general-purpose
   prompting on scientific tool orchestration?

This avoids assuming that specialised training is necessary.

### 13.1 Central hypothesis

> A relatively small general-purpose LLM, equipped with well-defined Rosolver
> tools, structured execution state and deterministic validation, may outperform
> a substantially larger untrained LLM on constrained scientific
> problem-solving tasks.

This is a **system-level** claim, not a model-size claim. It compares
`small model + harness` against `large model` (with and without the same
harness). If the harness differs between arms, the result measures the harness,
not the model.

### 13.2 What the data supports today

Verified counts (`task_type == "tool_selection"`):

| Split | Items | Domains | Distinct seeds | Distinct targets |
| --- | --- | --- | --- | --- |
| `sft.train.jsonl` | **448** | 10 | many | 271/448 |
| `sft.validation.jsonl` | 52 | mechanics, statistics, thermodynamics | — | — |
| `sft.test.jsonl` | 52 | chemistry 32, mechanics 20 | **3** | 31/52 |

- The 1184 figure quoted elsewhere is **all task types**; only 448 are
  `tool_selection`.
- No split leakage: 0 overlap in `experiment_id`, `seed_id`, or user prompts
  between train and test.
- The test split is narrow: it is built from 3 problem templates
  (`arrhenius_001`, `first_order_kinetics_ode_001`, `kinematics_velocity_001`),
  and 31 distinct targets out of 52 items.
- Full multi-step material exists: **520 trajectories** under
  `data/trajectories/*/events.jsonl` with per-step `action`, `arguments`,
  `result`, `status`, `ok`, plus `data/evaluation/{problems,observations,
  ground_truth,metrics,reference_solutions}`.

Consequence: a near-perfect score on the 52-item test demonstrates format
learning on three templates, not cross-domain generalisation. Any claim about
generalisation needs a **seed/domain-disjoint** holdout built from the 520
trajectories.

### 13.3 Experiment matrix

Hold the harness constant: same prompt builder
([`scripts/rsrc_prompts.py`](../scripts/rsrc_prompts.py)), same tool list, same
state format, same retry budget, temperature 0 for the primary run, k seeds for
pass@k.

| Arm | Model | Harness | Purpose | Result |
| --- | --- | --- | --- | --- |
| A | small (1.5B) | prompt only | floor | 4/52 `action_match`, 0/52 `args_exact` |
| B | small (1.5B) | tools + state + validation | hypothesis arm | **0/52** verified (repaired harness) |
| C | large (≥7B / API) | prompt only | untrained ceiling | 26/52 `action_match`, 0/52 `args_exact` |
| D | large (≥7B / API) | full harness | scale + harness | **17/52** verified (0.327) |
| E | small (1.5B), SFT | full harness | does training beat prompting | **20/52** verified (0.385), 4/12 experiments |

**Arm F (added later, not pre-registered): D + System One.** The ROADMAP's
§10.3 architecture — a fast policy owns action selection, the LLM owns
the arguments — was not one of the five pre-registered arms, but it is
the only configuration that tests whether the policy adds anything to a
model that can already re-plan (§13.6.11). It is reported separately
and is not folded into the §13.4 decision rule.

**Arm B's original 0/52 was a harness protocol failure, not a result**
(§13.6.7), and the number in the table above is its re-run on the
repaired harness. The two runs score the same; everything underneath
them does not (0 parse failures vs 39, 312 tool calls vs 78, 4 distinct
action types vs 0). See §13.6.9.

**Arm E's original 32/52 was measured on a harness that could not
distinguish step 1 from step 2, and is void** — not merely out of date.
Its re-run on the repaired harness scores **20/52**, with **0/12 on
first-order kinetics**, a family the SFT split *contains*, where the
original claimed 12/12 (§13.6.13.3a), and **20/20 on kinematics**, where
the original was right (§13.6.13.3). **Arm F's row is 26/52 verified
(0.500)**, against arm D's 17/52, with the gain concentrated on the
Arrhenius family the policy repairs (11/20 against 2/20).

Run A and C first. They answer "can a big untrained model do this?" without any
training. Run E only after a failure taxonomy exists.

### 13.4 Metrics

Per item, per arm:

- `valid_json` — parseable tool call.
- `action_match` — predicted action equals the reference action.
- `args_exact` — predicted `arguments` equals the reference `arguments`.
- per-action precision/recall/F1 and macro F1.
- multi-step only: verified final answer, steps to solution, verification pass
  rate, retries, tokens, latency, cost.
- report bootstrap 95% CIs; n=3 is not evidence.

Decision rule (pre-registered): the hypothesis is supported only if arm B beats
arm C by ≥15 points on verified end-to-end success with non-overlapping 95%
CIs. Otherwise reject it for this task slice.

### 13.5 Immediate sequence

1. **Pure SFT, full train split** (Arm E prerequisite).
   448 items, 3 epochs, `--grad-accum 16` ≈ 84 optimizer steps.
2. **SFT + GRG ablation** — identical config, `--lambda-sgo 0.1`. This is the
   only way to know whether the GRG penalty adds anything over plain SFT.
3. **Score all 52 test + 52 validation items**, per-action and per-domain.
4. **Build a seed/domain-disjoint holdout** from the 520 trajectories and
   rescore. Without this, generalisation claims are not supported.
5. **Untrained baselines (A, C)** on the same items and prompts, before any
   further training. **Both done**: arm C (SubQ) 26/52 `action_match`, 50/52
   `valid_json`; arm A (local 1.5B, no adapter, `cue`) 4/52 `action_match`,
   4/52 `valid_json`. Both 0/52 `args_exact`.
6. **Fix the label vocabulary in the dataset** (blocking for arms A and C).
   The SubQ arm reached 26/52 = 50.0% `action_match`, but 16 of the 26 misses
   were on two labels the prompt cannot express, so the reachable ceiling is
   36/52 = 69.2%. Until the prompt offers the same tool names the targets use,
   every arm is scored on a task that is partly unanswerable.
6a. **State the tool argument schemas in the multi-step agent prompt**
   (blocking for arms B and D). **Done** — see §13.6.7. The prompt listed
   tool names only, so no untrained model could know that `check_dimensions`
   needs `dims` or that `formulate` needs `relations`/`target`. The schemas
   are now derived from Rosolver's own `TOOL_SPECIFICATIONS`, so they cannot
   drift from the tools.
6b. **Require positive evidence in the evaluator's no-calibration branch.**
   **Done** — see §13.6.7.9. The branch fell through to `"accepted"` with an
   empty trajectory, inflating `verified_success` for every arm. Checked
   against every recorded run; no previously recorded decision moved.
7. **Fix the `operating_envelope` target** (see §13.6.1.1). Exact-match on
   instance-specific sampled bounds is not derivable from the prompt; quantise
   the bounds or score with a tolerance.
8. **Build the multi-step harness** (arms B and D). **Done** — see
   §13.6.3.1. The reference plan reaches 8/12 verified successes on the test
   split, which is the ceiling for the multi-step arms *on the corpus as it
   stands*. The 4 `arrhenius_001` experiments are structurally unanswerable
   as posed (`Ea` and `R` are not jointly identifiable from `k(T)` data);
   the curriculum fix in §13.6.3.5.1 (temperature centring, from
   `docs/REFS.md`) takes them to `accepted`, giving a 12/12 ceiling on a
   rebuilt corpus. **Rebuild the corpus with that fix before drawing final
   conclusions.**
9. **Run the multi-step arms.**
   - **Arm B, original harness** (1.5B base, `cue`): 0/52, 39 parse
     failures, 78/78 tool failures — a **harness protocol failure**, not
     a science failure: the prompt never stated the tool argument schema,
     so the model could not know which fields the tools accept (§13.6.7).
   - **Arm B re-run, repaired harness** (`cue`): **0/52**, 0 parse
     failures, **312 tool calls**, **4 distinct action types**, 52/52
     items ending at `max_steps`. The score is unchanged; what changed is
     that the original 0/52 was a harness artifact and this one is a
     **model result** (§13.6.9).
   - **Arm D** (large untrained, `cue`): **17/52**, `verified_success`
     0.327 (CI [0.083, 0.700]), 1/12 experiments; 24 of 52 items had the
     right science (§13.6.10).
   - **Arm E, original measurement (VOID)** (1.5B + SFT, `chat`): 32/52,
     **8/12 experiments = at the ceiling**, 0 parse failures, 312/312 tool
     calls executed — measured with the schema absent from the prompt,
     which favoured it (the SFT adapter had memorised the protocol the
     prompt omitted).
     **This measurement is now VOID, not merely superseded.** The
     re-run scores **0/12 on first-order kinetics**, where this claimed
     12/12, and the mechanism is the loop-collapse of §13.6.13.3a — a
     family the SFT split *contains*. The original harness's shorter,
     more forgiving step budget did not expose the repetition; the
     repaired harness, with the same six-step budget as every other
     arm, does. **A measurement taken on a harness that cannot
     distinguish step 1 from step 2 cannot measure whether a model
     advances.**
   - **Arm E, final measurement (repaired harness)**: **DONE — 20/52**,
     `verified_success` **0.385** (CI [0.000, 1.000]), **4/12
     experiments**, 0 parse failures, 100 tool failures, 110 schema
     normalisations, 5 distinct actions, mean 6.00 steps, mean 149.5 s /
     1 205 generated tokens per item.
     Per family: **Arrhenius 0/20, kinetics 0/12, kinematics 20/20**.
     It replaces the row above and closes the last not-like-for-like
     comparison: **all five arms are now on the repaired harness.**
9a. **Arm D + System One** — the large untrained model with the fast
    policy governing action selection (§13.6.11). The cleanest test of
    the ROADMAP's architecture, because the model has already shown it
    can re-plan unaided. **Done**: 52/52 items, **26 accepted** against
    arm D's 17, `verified_success` **0.500** (CI [0.000, 0.750]), 12
    repairs applied, 142 action overrides, 1 parse failure, 0 tool
    failures. The gain is on the family the policy repairs — **Arrhenius
    11/20 against arm D's 2/20** — with kinetics 0/12 (against 1/12) and
    kinematics 15/20 (against 14/20).
10. **Rebuild the `arrhenius_001` calibration target** with the centred
    parameterisation (§13.6.3.5.1): `k = k_ref*exp[-B*(1/T - 1/T_ref)]`,
    `B = Ea/R`, `T_ref` inlined in the equation string, back-transform
    `A = k_ref*exp(B/T_ref)` applied before the evaluator's recovery check.
    **Done for the re-run** — `scripts/patch_arrhenius_calibration.py` +
    `rerun_arrhenius_arm_e.sh`; all 4 Arrhenius experiments grade
    `accepted` with recovery 0.1–0.5% (§13.6.3.5.2). **Still outstanding:**
    retrain the SFT adapter on the patched split so the model produces the
    centred form unaided rather than relying on the harness repair, then
    re-score every arm against the 12/12 ceiling.
11. **Build the seed/domain-disjoint holdout** from the 520 trajectories
    (item 4 above) and rescore every arm on it. The current split has only
    12 distinct experiments across 3 seed families, so all CIs are wide and
    the arm E CI is [0.0, 1.0].
12. **Close the `cue` vs `chat` confound** between arms B and E with an arm B
    rerun in `chat` format (52 items, cheap).
13. **Give System One the authority the roadmap grants it** (§13.6.6).
    **Done**: a deterministic remediation layer, a policy-owned Arrhenius
    reparameterisation, `--system-one-enforce`, and two silent grading-path
    fixes. Verified end to end — 4/4 `accepted` on a live smoke run against
    the **original** corpus, with 0 decisions changed when the same fixes are
    applied to the recorded arm E and centred-Arrhenius runs.

#### 13.5.1 MUST TODO before production

> [!IMPORTANT]
> **These are not optional follow-ups. They are production blockers.** The
> Section 1 programme is complete as a *measurement*, not as a *product*.
> Nothing here may be dropped, merged into "nice to have", or deferred past
> the first production deployment. Each item closes a defect that the
> completed runs proved is real; the parenthetical notes why it cannot be
> skipped.

1. **Add the state block — calibration tier, r² and parameter
   correlation — to the observation, then re-run every arm.**
   `render_state` currently emits only `{"action", "status"}`, and that
   single fact is the shared cause of all three arm failures
   (§13.6.13.5). The benchmark is only like-for-like if every arm is
   re-scored on the same richer observation, so this is one experiment,
   not five. *(Without it the loop-collapse of §13.6.13.3a cannot be
   distinguished from a model that has nothing left to try.)*
2. **Re-run arm B in the `chat` prompt format.** Arm B (`cue`) and arm E
   (`chat`) currently differ in two variables at once, so the +38.5-point
   gap is partly a formatting effect. 52 items, cheap. *(The `cue` vs
   `chat` confound is the only remaining comparison in the programme that
   is not single-variable.)*
3. **Train arm 2 (SFT + GRG, λ\_{sgo} = 0.1) on the identical seed and
   config as arm 1.** It is the only arm that can tell whether the GRG
   penalty adds anything over plain SFT, and it is the ablation the plan
   §13.3 promised. *(Without it the programme cannot attribute any effect
   to GRG at all.)*
4. **Build the seed/domain-disjoint holdout from the 520 trajectories and
   rescore every arm.** The current test split has only 12 distinct
   experiments across 3 seed families, which is why every 95% CI is wide
   and arm E's is `[0.000, 1.000]`. *(A CI that spans the whole unit
   interval cannot support a production claim, whatever the point
   estimate.)*
5. **Retrain the SFT adapter on the centred-Arrhenius curriculum.** The
   harness repair and System One's reparameterisation fix the *plumbing*;
   the policy still cannot write `k = k_ref*exp[-B*(1/T − 1/T_ref)]`
   unaided, because the SFT split contains **zero** Arrhenius items
   (0/448 train, 0/52 validation). *(Shipping a model that depends on a
   deterministic patch is shipping the patch, not the model.)*

```bash
# arm B: small model + full harness  [DONE]
.venv/bin/python scripts/benchmark_rsrc.py --backend local \
  --model Qwen/Qwen2.5-Coder-1.5B-Instruct --split test \
  --prompt-format cue --agent-loop --max-steps 6 \
  --out artifacts/bench_agent_base.jsonl

# arm E: small model + SFT + full harness  [DONE]
.venv/bin/python scripts/benchmark_rsrc.py --backend local \
  --model Qwen/Qwen2.5-Coder-1.5B-Instruct \
  --adapter artifacts/sft_full_pure/final_adapter --split test \
  --prompt-format chat --agent-loop --max-steps 6 \
  --out artifacts/bench_agent_sft.jsonl

# arm D: large untrained model + full harness  [DONE -- 17/52, §13.6.10]
SUBQ_API_KEY=... MAX_ITEMS=2 ./benchmark_subq_agent.sh   # smoke test first
SUBQ_API_KEY=... ./benchmark_subq_agent.sh                # full 52

# arm D + System One: the same large model, with the fast policy governing
# action selection. The policy is backend-agnostic -- it operates on the
# execution state, not on the model -- so the same artifact governs both
# the 1.5B and the large arm, which isolates the model variable.
set -a && source .env && set +a
MAX_ITEMS=2 ./benchmark_subq_agent_sys1.sh   # smoke test first
./benchmark_subq_agent_sys1.sh                # full 52

# arms B and E re-run on the repaired harness (tool schema + reply format in
# the prompt) -- see §13.6.7 and §13.6.9; these supersede the recorded
# 0/52 and 32/52 numbers.
#
# Do NOT `rm` the output: the benchmark is resumable and would skip every
# item, and a re-run must never destroy the measurement it replaces.
# `run_section1_arms.sh` archives the previous artifact under a timestamp
# and then runs the arm.
rm -f artifacts/bench_agent_base.jsonl
.venv/bin/python scripts/benchmark_rsrc.py --backend local \
  --model Qwen/Qwen2.5-Coder-1.5B-Instruct --split test \
  --prompt-format cue --agent-loop --max-steps 6 \
  --out artifacts/bench_agent_base.jsonl

rm -f artifacts/bench_agent_sft.jsonl
.venv/bin/python scripts/benchmark_rsrc.py --backend local \
  --model Qwen/Qwen2.5-Coder-1.5B-Instruct \
  --adapter artifacts/sft_full_pure/final_adapter --split test \
  --prompt-format chat --agent-loop --max-steps 6 \
  --out artifacts/bench_agent_sft.jsonl
# ... or, equivalently (it clears the output first, because the benchmark
# is resumable and would otherwise skip every item):
./rerun_arm_e.sh

# the whole programme, serialised, archiving each arm's previous artifact
./run_section1_arms.sh all
./run_section1_arms.sh report

# arm E, Arrhenius section only, against the centred curriculum  [DONE]
./rerun_arrhenius_arm_e.sh

# System One as the fast action-selection policy  [DONE]
.venv/bin/python scripts/benchmark_rsrc.py --backend local \
  --adapter artifacts/sft_full_pure/final_adapter --split test \
  --prompt-format chat --agent-loop --max-steps 8 \
  --system-one artifacts/system_one --system-one-guide --system-one-enforce \
  --seed-filter arrhenius \
  --out artifacts/bench_agent_sys1_arrhenius.jsonl

# compare the three Arrhenius-capable runs, per experiment
.venv/bin/python scripts/compare_system_one_runs.py

# the final arm table: every arm, every metric, read from the artifacts
.venv/bin/python scripts/final_arm_table.py

# the decision rule (§13.4), applied mechanically to the recorded arms
.venv/bin/python scripts/apply_decision_rule.py

# the §13.6.13 comparison tables, regenerated as Markdown from the artifacts
.venv/bin/python scripts/section1_tables.py

# the trajectory profiles, the identifiability-fix profile, the action histograms
.venv/bin/python scripts/headline_findings.py

# the secondary, post-hoc metric: scientific move rate and threshold-limited count
.venv/bin/python scripts/scientific_move_rate.py

# the identifiability threshold sensitivity analysis
.venv/bin/python scripts/identifiability_sensitivity.py

# re-grade every recorded run with the current evaluator
.venv/bin/python scripts/regrade_all_runs.py

# the completion gate: no absolute paths, no broken links, every arm run
# complete, no benchmark left running, every cited claim matches the data
.venv/bin/python scripts/section1_gate.py

# the claim verifier on its own: every checkable §13.6.13 number against
# the recorded artifacts
.venv/bin/python scripts/verify_section1_claims.py
```

[`rerun_arrhenius_arm_e.sh`](../rerun_arrhenius_arm_e.sh) patches the
Arrhenius calibration target to the centred (identifiable) form with
[`scripts/patch_arrhenius_calibration.py`](../scripts/patch_arrhenius_calibration.py),
re-runs arm E on that section only (via `--seed-filter arrhenius`), and
compares against the original run with
[`scripts/compare_arrhenius_runs.py`](../scripts/compare_arrhenius_runs.py).
`DRY_RUN=1` patches and reports without calling the model. Results and the
three-stage failure analysis are in §13.6.3.5.2.

[`benchmark_subq_agent.sh`](../benchmark_subq_agent.sh) is a thin wrapper over
`scripts/benchmark_rsrc.py --backend subq --agent-loop`, mirroring
[`benchmark_subq_full.sh`](../benchmark_subq_full.sh) for the single-turn
arms. It defaults to `REASONING_EFFORT=low` and `MAX_NEW_TOKENS=4096`
(reasoning tokens count against that budget) and pipes output through `tee`
to `<out>.log` so a long run's progress stays checkable.

Commands:

```bash
# 1. Pure SFT
.venv/bin/python scripts/sft_grg_rsrc.py --epochs 3 --lr 2e-4 --batch-size 1 \
  --grad-accum 16 --lambda-sgo 0 --device mps --output-dir artifacts/sft_full_pure

# 2. SFT + GRG (same seed)
.venv/bin/python scripts/sft_grg_rsrc.py --epochs 3 --lr 2e-4 --batch-size 1 \
  --grad-accum 16 --lambda-sgo 0.1 --sgo-variant pure --device mps \
  --output-dir artifacts/sft_full_grg

# 3. Full-split scoring
.venv/bin/python scripts/eval_adapter_section1.py \
  --adapter-dir artifacts/sft_full_pure/final_adapter \
  --split test --max-samples 52 --prompt-format chat \
  --json-out artifacts/eval_sft_full_pure_test.json
```

For the local untrained baseline (arm A) use the same harness as the SubQ arm
so the item set, prompt format and scorer are identical:

```bash
.venv/bin/python scripts/benchmark_rsrc.py --backend local \
  --model Qwen/Qwen2.5-Coder-1.5B-Instruct --split test \
  --prompt-format cue --temperature 0 --max-new-tokens 512 \
  --out artifacts/bench_local_test.jsonl
```

Arms A–D now share one harness:
[`scripts/benchmark_rsrc.py`](../scripts/benchmark_rsrc.py) (local HF + SubQ
backends, shared prompts/scoring, resumable JSONL, raw generations, per-action
and per-domain metrics, seed-clustered bootstrap CIs).
[`benchmark_subq_full.sh`](../benchmark_subq_full.sh) is a thin wrapper for the
SubQ arm, not a separate benchmark. It still measures single-turn next-action
prediction only; executing tools, feeding structured state back, and grading the
verified final answer remain to be built before the central hypothesis can be
tested.

```bash
# Local base model (arm A / C floor)
.venv/bin/python scripts/benchmark_rsrc.py --backend local \
  --model Qwen/Qwen2.5-Coder-1.5B-Instruct --split test --prompt-format chat

# Local SFT adapter (arm E)
.venv/bin/python scripts/benchmark_rsrc.py --backend local \
  --model Qwen/Qwen2.5-Coder-1.5B-Instruct \
  --adapter artifacts/sft_full_pure/final_adapter --prompt-format chat

# SubQ API arm
SUBQ_API_KEY=... ./benchmark_subq_full.sh
```

---

### 13.6 Results

Placeholder tables. Fill these in as runs complete; do not move them to another
file.

### 13.6.1 Pure SFT, full train split (Arm E prerequisite)

Status: **training complete; local evaluation running with KV-cache decoding**.

Command/settings:

```text
train items: 448 (tool_selection)   epochs: 3   lr: 2e-4
batch: 1   grad-accum: 16   prompt: chat   lambda_sgo: 0
total optimizer steps: 84 (warmup 2)   trainable params: 18,464,768 (1.18%)
adapter: artifacts/sft_full_pure/final_adapter  (71 MB, all 7 linear projections)
wall clock: ~2h15m on MPS
```

Training:

| Step | Loss | Token acc | LR |
| --- | --- | --- | --- |
| 1 | 0.9541 | 0.794 | 2.00e-04 |
| 10 | 0.4968 | 0.874 | 1.95e-04 |
| 20 | 0.1582 | 0.947 | 1.77e-04 |
| 30 | 0.1061 | 0.961 | 1.48e-04 |
| 40 | 0.1428 | 0.946 | 1.11e-04 |
| 50 | 0.0923 | 0.965 | 7.35e-05 |
| 60 | 0.0816 | 0.970 | 3.94e-05 |
| 70 | 0.0881 | 0.967 | 1.40e-05 |
| 80 | 0.1014 | 0.961 | 1.17e-06 |

Final teacher-forced validation (32 held-out `tool_selection` items):
**loss 0.1836, token accuracy 0.935**.

Note: the validation split is only sampled up to `--eval-samples` (default 32),
so this is a partial-split estimate, not the full 52.

#### Local decoding performance: KV cache

`model.generate` hard-asserts on this MPS + 151936-vocab combination, so
[`scripts/benchmark_rsrc.py`](../scripts/benchmark_rsrc.py) decodes by hand.
The first implementation re-ran the full sequence for every token and cost
**161–486 s per item** (≈220 s mean), which would put the 52-item arm at ~3
hours. A KV-cache path was added and verified against the slow path on one
item (559 prompt tokens, 95 generated tokens):

| Path | Time | Tokens | Output identical |
| --- | --- | --- | --- |
| no cache | 280.5 s | 95 | — |
| KV cache | **11.0 s** | 95 | **yes** (token-for-token) |

~25× speedup with bit-identical greedy output. The cache path is the default
(`--no-kv-cache` restores the old behaviour) and the flag is recorded in each
JSONL record as `kv_cache`.

#### 13.6.1.4 The `past_key_values` deprecation warning (resolved, no performance impact)

Running the cached decoder emitted one `FutureWarning` per generated token:

```
FutureWarning: `past_key_values` is deprecated and will be removed in version
5.40.0 for `Qwen2ForCausalLM.forward`. Use `cache` instead.
[transformers] `past_key_values`/`cache_params` are deprecated. Use `cache` instead.
```

**It was not a slowdown.** A/B timing of 40 cached forward passes:

| Path | Time (40 tokens) |
| --- | --- |
| `cache=` | 1.602 s |
| `past_key_values=` | 1.567 s |

The 2% difference is noise against a ~40 ms/token MPS forward pass; the
warning emission is a `warnings.warn` call and a kwarg rename, both
microseconds. It was **not** the cause of the 46.8 s/item mean latency in
arm E — that is dominated by the model forward passes themselves.

It was still a real bug, for two reasons:

1. The deprecated kwarg is **removed in transformers 5.40**; the decoder would
   break on upgrade.
2. The warning was emitted **once per token**, i.e. 64 warnings for a 64-token
   generation — it made the long-run logs unreadable and would have buried the
   per-item progress lines.

**Root cause.** `PeftModelForCausalLM.forward` does not list `cache` as an
explicit parameter — it takes `**kwargs` and forwards them:

```
params: ['input_ids', 'attention_mask', 'inputs_embeds', 'labels',
         'output_attentions', 'output_hidden_states', 'return_dict', 'task_ids', 'kwargs']
has 'cache': False
```

The decoder probed `inspect.signature(forward).parameters` for a literal
`cache` parameter, concluded "not supported", and fell back to passing
`past_key_values=` — which then tripped the `@deprecate_kwarg` decorator on
`Qwen2ForCausalLM.forward` on every call. The probe was the wrong test: a
`**kwargs`-accepting wrapper supports `cache=` even though the name does not
appear in the signature.

Two fixes were applied to
[`scripts/benchmark_rsrc.py`](../scripts/benchmark_rsrc.py):

- `_forward_with_cache` now treats a `VAR_KEYWORD` parameter as accepting
  `cache=`, so PEFT-wrapped models take the modern path.
- `_cache_from_output` reads `out.cache` first. `out.past_key_values` is a
  deprecated alias *property* in transformers 5.x — merely reading it logs the
  `[transformers]` line.

Verification after the fix: **64 FutureWarnings → 0**, the `[transformers]`
log line is gone, the generated text is byte-identical to the pre-fix output,
and the cached/uncached paths still agree token-for-token (the property the
benchmark's resume logic depends on).

Evaluation — `sft.test.jsonl` (52 items), arm E local + SFT adapter, `chat`
prompt, temperature 0, `max_new_tokens` 512, KV-cache decoding, via
[`scripts/benchmark_rsrc.py`](../scripts/benchmark_rsrc.py) (same harness and
scorer as the SubQ arm). Artifacts:
`artifacts/bench_sft_full_pure_test.jsonl`,
`artifacts/bench_sft_full_pure_test.summary.json`.

| Metric | Value |
| --- | --- |
| valid_json | **1.000 (52/52)** |
| action_match | **1.000 (52/52)** |
| action_match CI (seed-clustered) | [1.000, 1.000] |
| args_exact | **0.846 (44/52)** |
| macro_f1 | **0.875** |
| empty_outputs | 0 |
| mean output tokens | 140 |
| mean latency | 46.8 s |

Per-action (all F1 = 1.000): `dimensional_analysis` (12),
`formulation` (8), `calibration` (8), `rank_candidates` (8), `scale_audit` (8),
`simulation` (4), `stiffness_analysis` (4). Per domain: chemistry 32/32,
mechanics 20/20. Per seed: 52/52 on all three clusters.

**This is the first arm to be scored on all 52 items, including the 16 items
the prompt vocabulary cannot express.** The model produces `scale_audit` and
`rank_candidates` — the canonical labels — because it was trained on those
labels, not because it was offered those tool names.

### 13.6.1.1 The 8 `args_exact` misses are a data artefact, not a model error

All 8 misses share one cause: the reference `operating_envelope` carries the
**exact sampled bounds of that instance**, while the model reproduces the
**nominal bounds from the problem statement**.

Example (gold → prediction):

```json
"T": [304.0208639497, 599.819...]   →   "T": [300.0, 600.0]
```

The remaining keys (`dims`, `equation`, `A`, `Ea`, `R` bounds) match exactly.
The model is being asked to recover a value that is only observable from the
reference trajectory, not derivable from the prompt. So `args_exact` on this
split is partly an unanswerable quantity, in the same way `scale_audit` was an
unanswerable action.

Fix options for the dataset: quantise the envelope bounds before emitting the
target, or score the envelope with a tolerance instead of exact equality.

### 13.6.1.2 Headline comparison

| Arm | Model | Prompt | valid_json | action_match | args_exact | macro F1 |
| --- | --- | --- | --- | --- | --- | --- |
| A | Qwen2.5-Coder-1.5B, **no adapter** | `cue` | 0.077 | 0.077 (4/52) | 0.000 | 0.436 |
| C | SubQ `savant-1.4` (API, size unknown) | `cue` | 0.962 | 0.500 (26/52) | 0.000 | 0.575 |
| E | Qwen2.5-Coder-1.5B + SFT LoRA | `chat` | **1.000** | **1.000 (52/52)** | **0.846** | **0.875** |

Arm A artifacts: `artifacts/bench_local_base_test.jsonl`,
`artifacts/bench_local_base_test.summary.json`.

Arm A detail: `valid_json` 4/52 — the untrained model essentially never emits
a JSON tool call; it names the tool in prose and then keeps talking. 37 of 52
generations hit the 512-token cap without terminating. Extracted actions
(rescored with the prose patterns):

| Gold | Predicted | Count |
| --- | --- | --- |
| `dimensional_analysis` | `formulation` | 8 |
| `calibration` | `calibration` | 8 |
| `rank_candidates` | `validate_results` | 8 |
| `scale_audit` | `validate_results` | 8 |
| `formulation` | `formulation` | 7 |
| `simulation` | `simulation` | 4 |
| `stiffness_analysis` | `stiffness_analysis` | 4 |
| `dimensional_analysis` | `simulation` | 3 |
| `dimensional_analysis` | `dimensional_analysis` | 1 |
| `formulation` | none | 1 |

Per seed: `first_order_kinetics_ode_001` 4/12, `arrhenius_001` 0/20,
`kinematics_velocity_001` 0/20. All 4 hits are `calibration`.

Caveats, stated plainly: arm E uses the `chat` template while A and C use
`cue`; the API model's size is unknown; and the SFT model was trained on this
exact label vocabulary while A and C were not. This is a **format and
label-learning result**, not yet a test of the central hypothesis: it shows
that a 1.5B model can learn the task perfectly and that an untrained model
cannot infer the label space from the prompt. It says nothing yet about
multi-step tool execution, structured state, or deterministic validation.

**These three arms are single-turn.** They measure whether the model can
name the right tool and its arguments in one reply. The central hypothesis
is about *multi-step* execution with real tool calls and deterministic
verification, which is measured by arms B, D and E in the agent loop
(§13.6.7–§13.6.9). The single-turn table is kept because it isolates the
output-contract contribution, which is what arm E's SFT adapter buys.

### 13.6.1.3 What the three arms actually separate

The SFT adapter's contribution decomposes into two measurable parts:

| Capability | Arm A (1.5B base) | Arm E (1.5B + SFT) | Delta |
| --- | --- | --- | --- |
| Output contract (`valid_json`) | 0.077 | 1.000 | +0.923 |
| Label selection (`action_match`) | 0.077 | 1.000 | +0.923 |
| Argument construction (`args_exact`) | 0.000 | 0.846 | +0.846 |

Arm A shows the base model has *some* latent competence — it names
`calibration`, `simulation` and `stiffness_analysis` correctly — but it cannot
express the contract and it is systematically biased toward `formulation`
(8/12 `dimensional_analysis` items answered `formulation`) and toward
`validate_results` on the two unreachable labels (16/16). Arm E removes both
biases.

Note on arm A's 0.077 `action_match`: it is a floor produced by a scorer that
must read prose. The extractor patterns were extended (`tool call is \`x\``,
`tool call is to "x"`) after the run and the artifact was rescored offline;
the number above is post-rescore. A stricter reading of the same generations
is 4/52 for JSON output.

Evaluation — `sft.validation.jsonl` (52 items): _pending_

Per-action breakdown: see
`artifacts/bench_sft_full_pure_test.summary.json` (above table).

### 13.6.2 SFT + GRG ablation

Status: **not run yet**. Still open.

The pure-SFT arm (13.6.1) already reaches 52/52 `action_match`, so the GRG
penalty has almost no headroom on this metric. The ablation must therefore be
judged on the harder quantity — `args_exact` (0.846) — and on the
seed/domain-disjoint holdout (13.6.3), where pure SFT is not saturated.

| Metric | Pure SFT | SFT + GRG (λ=0.1) | Δ |
| --- | --- | --- | --- |
| valid_json | _tbd_ | _tbd_ | |
| action_match | _tbd_ | _tbd_ | |
| args_exact | _tbd_ | _tbd_ | |
| macro_f1 | _tbd_ | _tbd_ | |

**Note on the ablation's own premise.** The pure-SFT arm's `action_match` is
saturated *on this split*, and the split is 52 items drawn from the same
three seed families as the training data. That saturation is exactly why
the holdout (§13.6.3) is not optional: without it, the ablation measures
a ceiling and cannot show what the GRG penalty does. The ablation and the
holdout are therefore one piece of work, not two.

### 13.6.3 Seed/domain-disjoint holdout

Status: **holdout not built yet**. This is the programme's largest open
item, and it is the reason the generalisation claims in §13.6.13 are
scoped to "this slice" rather than stated as general findings.

| Arm | Items | verified success | 95% CI | notes |
| --- | --- | --- | --- | --- |
| small prompt only | _tbd_ | | | |
| small + harness | _tbd_ | | | |
| large prompt only | _tbd_ | | | |
| large + harness | _tbd_ | | | |
| small SFT + harness | _tbd_ | | | |

The corpus has **520 trajectories** to draw from
(`data/releases/rsrc-v0.1.0/policy`), against 448 SFT training items
drawn from the same three seed families as the 52 test items. A
domain-disjoint holdout — families the model never saw, in the same
`tool_selection` task shape — is what would turn "the trained model is
perfect on the families it was taught" into a claim about generalisation.
Until it exists, the trained arm's perfect score inside its curriculum
must be read as a **ceiling effect**, not as evidence of capability.

### 13.6.3.1 Multi-step harness (built) — reference-plan validation

[`scripts/rsrc_agent_harness.py`](../scripts/rsrc_agent_harness.py) implements
the loop required by arms B and D:

- the model proposes one tool call; the harness parses it (JSON `action`,
  JSON `tool`, or prose) and executes it through the **real** Rosolver
  adapter (`src/rsrc/adapters/rosolver.py`) — no simulated results;
- the real tool result is fed back into the prompt as structured state, in the
  exact `Actions already taken: [...]` shape the curated corpus uses, so
  single-turn and multi-step prompts stay identical in form;
- the trajectory is graded by the repo's own deterministic evaluator
  (`src/rsrc/evaluation/evaluator.py`) against the isolated ground truth,
  producing `accepted` / `rejected` / `inconclusive`.

Three integration defects were found and fixed while wiring it to Rosolver:

1. **Observation references were not executable.** The corpus stores
   `"data": {"$ref": "public/observations/x.parquet"}`. Rosolver's calibration
   tools accept inline column mappings or `data_path`; the placeholder
   produced `ValueError: could not convert string to float`. The harness now
   resolves the reference to `data_path`, converting the parquet table to CSV
   (cached under `data/artifacts/agent_tables/`).
2. **Action names did not match the adapter.** The corpus labels
   `dimensional_analysis:C` and `stiffness_analysis`; Rosolver exposes
   `dimensional_analysis` and `verification`. The harness maps them.
3. **The result digest lost the fit metrics.** The evaluator reads
   `result.metadata.metrics.r2`; a compact digest dropped it, so every
   calibration looked like "no r2 metric". The calibration step is now
   re-executed with its full result for grading.

Validation: running the **reference plan** (the curated target actions and
arguments, executed for real) over all 12 distinct test experiments gives:

| Seed | Items | Decision | r2 | Reason |
| --- | --- | --- | --- | --- |
| `kinematics_velocity_001` | 4 | accepted | 0.9995–0.9999 | calibration converged, parameters identifiable, dimensions consistent |
| `first_order_kinetics_ode_001` | 4 | accepted | n/a | simulation and verification evidence; parameter recovery not exercised |
| `arrhenius_001` | 4 | inconclusive | 0.9859–0.9994 | good fit but the Arrhenius parameters are not jointly identifiable |

**8/12 accepted on the reference plan.** The harness is therefore able to
produce a verified success, and it can also surface the repo's own
`inconclusive` status where the evidence does not support a claim — the
Arrhenius cases are exactly that case, and the evaluator says so rather than
converting them to successes.

This is the ceiling for the multi-step arms **on the corpus as it stands**: a
perfect planner reaches 8/12 on the current test split. Arms B and D must be
compared against that ceiling, not against 12/12. The curriculum fix in
§13.6.3.5.1 raises the ceiling to 12/12 on a rebuilt corpus.

Known limits of the current harness, recorded before it is used for the
hypothesis test:

- The evaluation set has only **12 distinct experiments** (52 items are 3–5
  states of each). A seed/domain-disjoint holdout must be built from the
  remaining trajectories.
- Only three states per experiment are executable in sequence by the
  reference plan; the loop itself is not limited to five steps.
- `report` actions need a Rosolver project ledger; the harness does not yet
  create one per run, so the report step is not exercised end to end.

### 13.6.3.2 End-to-end smoke test of the agent loop

The loop was run with the SFT adapter on the first two test items
(`--agent-loop --max-steps 3 --prompt-format chat`):

```
1/2 | rsrc-sft-e1ca3a1296 decision=inconclusive steps=3 calls=3
2/2 | rsrc-sft-621fd47f73 decision=inconclusive steps=3 calls=3

verified_success: 0.000 | parse_failures: 0 | mean tool fails: 0.00
actions used: dimensional_analysis 2, formulation 2, calibration 2
mean latency: 20.4 s | mean gen tokens: 409
```

Both items ran the correct three-step sequence with valid arguments, every
tool call succeeded, and the calibration was graded from its real result
(`r2 = 0.99919`, `rmse = 13.78`, `bic = 1632.7`, `converged = true`). The
decision is `inconclusive` for the same reason the reference plan gives on
these experiments: the Arrhenius parameters are not jointly identifiable, so
the evaluator refuses to present the fit as a recovered law.

Two things this establishes:

1. The loop works end to end — real Rosolver calls, real state feedback, real
   deterministic grading, no parse failures, no tool failures.
2. **The `inconclusive` status is not a harness defect.** It is the repo's
   evaluator refusing an unsupported claim, and it fires identically for a
   perfect planner and for the model. That is exactly the behaviour the
   research programme needs, but it means `verified_success` must be reported
   with the decision breakdown, not as a single number.

The smoke test was re-run after the `past_key_values` deprecation fix (see
§13.6.1.4). The result is identical — same decisions, same action sequence,
same latency (20.28 s vs 20.4 s mean) — but the log is now clean: previously
each of the 409 generated tokens emitted a `FutureWarning`, which buried the
per-item progress lines in long runs.

### 13.6.3.3 Arms B and E: the full harness on 52 items

> **SUPERSEDED — historical snapshot.** This section records the **original**
> arm B and arm E runs, taken on the harness *before* the nine protocol
> repairs of §13.6.7. **Both of those original measurements are void**
> (§13.6.9 and §13.6.13.3a): arm B's 0/52 was a harness protocol failure,
> and arm E's 32/52 was measured on a harness that could not distinguish
> step 1 from step 2. The **repaired-harness** results are in §13.6.9
> (arm B: 0/52) and §13.6.13 (arm E: 20/52), and the final arm table is
> in §13.6.13.1. This section is kept for the record because the repairs
> are only legible against the defect they fixed.

Status at the time of writing: **complete** (B and E). Arm D (SubQ +
harness) was still pending and was the load-bearing run for the central
hypothesis.

Setup: same 52 test items, `--agent-loop --max-steps 6`, temperature 0,
`max_new_tokens` 512, KV-cache decoding. Arm B = 1.5B base, `cue` prompt,
no adapter (`artifacts/bench_agent_base.jsonl` +
`.summary.json`). Arm E = 1.5B + SFT adapter, `chat` prompt
(`artifacts/bench_agent_sft.jsonl` + `.summary.json`).

| Metric | Arm B (base, `cue`) | Arm E (SFT, `chat`) |
| --- | --- | --- |
| verified_success (items) | **0/52** | **32/52 (61.5%)** |
| experiments fully accepted | 0/12 | **8/12** |
| parse failures | 39 items / 39 total | **0** |
| tool calls failed | 78/78 executed | **0/312** |
| decisions | 52 inconclusive | 32 accepted, 20 inconclusive |
| mean steps | 2.48 | 6.00 (cap) |
| mean latency | 89.9 s | 44.6 s |
| mean gen tokens | 1148 | 902 |

#### The "mid-run flip" is the dataset ordering, not a code change

Arm E's decisions are inconclusive for items 0–19 and accepted for items 20–51.
The test file is **grouped by seed family** — items 0–19 are `arrhenius_001`,
20–31 `first_order_kinetics_ode_001`, 32–51 `kinematics_velocity_001` — and
record order matches dataset order exactly. The decision sequence is a step
function of the seed sequence with no exceptions. Three checks rule out a
code change mid-run:

1. re-grading all 52 recorded trajectories with the current code changes
   **0** decisions;
2. the SFT adapter emits JSON tool calls, so the prose-pattern parser fix
   (§13.6.3.4) is dead code on this arm — old and new parsers agree on every
   arm E generation;
3. the arm E run completed at 11:27, the parser edit landed at 11:05, and the
   items after the edit are in the same seed block as those before it.

#### Arm E hits the ceiling set by the reference plan

Per experiment (each item is one state of one experiment):

| Seed family | Items | Experiments | Decisions | Reason |
| --- | --- | --- | --- | --- |
| `arrhenius_001` | 20 | 4 | all **inconclusive** | good fit but parameters are not jointly identifiable |
| `first_order_kinetics_ode_001` | 12 | 4 | all **accepted** | simulation and verification evidence only |
| `kinematics_velocity_001` | 20 | 4 | all **accepted** | calibration converged, strong fit, identifiable, dimensions consistent |

**8/12 experiments fully accepted — exactly the reference-plan ceiling from
§13.6.3.1.** On every experiment the evaluator is willing to accept, arm E is
perfect: 0 parse failures and 312/312 tool calls executed successfully.

The 20 `arrhenius` items are all `inconclusive` for the same documented
reason. Notably the model's calibrations are *good*: r2 ≈ 0.9992, converged,
recovered parameters within 5% relative error
(`max_relative_error = 0.050`, `recovered: true`,
`structural_match: true`). The evaluator still refuses to present the fit as
a recovered law because the Arrhenius parameters are not jointly
identifiable. Whether this conservatism is correct or the true ceiling is
12/12 is an open item (§13.6.3.5).

#### Arm B fails at the protocol layer, not the science layer

All 52 arm B items are inconclusive, for three stacked reasons:

1. **39/52 items never emitted a tool call.** The base model wrote prose —
   'The next Rosolver tool call to be made is "calibrate"' followed by
   argument *descriptions* in English ("A: The pre-exponential factor") and
   then degenerated into repetition until the 512-token cap. It picked the
   right tool family (30 × calibrate, 9 × verify) but never a call.
2. **78/78 executed calls failed on argument schema.** When the base model
   did emit JSON, it used the *problem* schema from the prompt
   (`variables: [{name, unit}]`) instead of the *tool* schema
   (`dims: {symbol: unit}`): 48 × dimensional_analysis
   ("Provide non-empty 'dims'"), 10 × formulation (missing
   `relations`/`target`), 10 × calibration (no data reference), 10 ×
   validate_results (no simulation). The model knows the science vocabulary
   but has never been trained on the tool-call protocol.
3. A parser gap (§13.6.3.4) initially classified the 39 prose items as
   unparseable; after the fix they parse, but their arguments are still
   prose descriptions, so the calls would still fail. The 0/52 stands.

#### What this pair does and does not show

- It shows the SFT adapter transfers from single-turn next-action prediction
  (52/52) to the full tool loop (8/12 experiments at the ceiling, zero
  protocol failures). That is the value of specialised training under the
  harness.
- It does **not** test the central hypothesis. That needs arm D (SubQ large +
  harness): if the large untrained model also fails at the protocol layer,
  the winner is *training*; if it passes, tools + prompting suffice and the
  small model's advantage is cost. Arm D is the load-bearing run.
- The B↔E comparison carries a `cue` vs `chat` prompt-format confound. An
  arm B run with `--prompt-format chat` would isolate it (cheap: 52 items).
- `verified_success` for arm E is 0.615 with a clustered 95% CI of
  **[0.0, 1.0]**. With outcomes perfectly correlated within 3 seed clusters,
  the bootstrap has nothing to resample — the CI measures the blocked
  `arrhenius` family, not arm E's quality. Report the per-experiment table,
  not the item fraction.

### 13.6.3.4 Parser defect found by arm B (fixed)

The prose parser in [`scripts/eval_adapter_section1.py`](../scripts/eval_adapter_section1.py)
matched `tool call is "X"` but not the base model's phrasing
`tool call to be made is "X"`, so 39 arm B items were recorded as
`unparseable_tool_call` even though they named a known tool. The pattern was
generalised to allow a verb phrase (`to be made`, `that should be made`,
`to perform`, ...) between "call" and the copula. After the fix all 39 items
parse (30 × `calibrate`, 9 × `verify`).

Two scoring consequences, recorded so the numbers are read correctly:

- **Arm B's 0/52 does not change.** The prose items name a tool but give
  argument *descriptions*, not values, so the executed calls would still
  fail. The fix changes the failure classification (parse failure → tool
  failure), not the outcome.
- **The arm A/C single-turn results (§13.6.4) predate this fix.** Their
  `valid_json` metric required a JSON object, so prose generations were
  already counted invalid there — the fix does not retroactively change
  those numbers, and `--rescore` on old records will now extract actions
  from prose that was previously scored as no-action. Re-scored arm A
  numbers after this fix would differ from the recorded ones; the recorded
  numbers are the ones of record.

### 13.6.3.5 The `arrhenius` identifiability rejection: resolved (evaluator is correct)

**Verdict: the evaluator is right on the corpus as it stands. The 20
`arrhenius` items are unanswerable as posed, and the reason is structural,
not a threshold artefact.** A curriculum fix that makes them answerable is in
§13.6.3.5.1.

The criterion lives in Rosolver, not in this repo's evaluator:
`src/rsrc/evaluation/evaluator.py` simply mirrors
`result.admissibility_tier` (`identifiability_warning` ⇒ not identifiable).
Rosolver's `_analyze_identifiability`
(`.venv/src/rosolver/rosolver/numerical.py`) marks a fit non-identifiable on
any of: zero local sensitivity, `n_obs <= n_params`, Jacobian rank <
n_params, condition number > 1e8, or any parameter pair with |r| ≥ 0.98.

For `k = A*exp(-Ea/(R*T))` calibrated on the `arrhenius_001` observations:

```
rank 2 of 3 parameters
correlation matrix      A      Ea      R
                      [1.000, 0.9855, -0.9855]
                      [0.9855, 1.000, -1.0000]
                      [-0.9855, -1.0000, 1.000]
warnings: rank-deficient (2 < 3); near-collinear (A,Ea) r=+0.9855;
          (A,R) r=-0.9855; (Ea,R) r=-1.0000
```

**Why this is structural.** In log space the Arrhenius law is *linear*:

```
ln(k) = ln(A) - (Ea/R)*(1/T)
```

The design matrix has rank exactly 2 for any data. `A` and the ratio `Ea/R`
are identifiable; **`Ea` and `R` separately never are**. Scaling `Ea` and `R`
by any common factor gives bit-identical predictions — verified numerically
(max |Δk| = 0.0 for scale factors 0.5, 0.9, 1.0, 1.1, 2.0). This is the
textbook Arrhenius degeneracy, and the evaluator is right to refuse to
present the fit as a recovered law.

**The apparent 5% recovery was an artefact of the corpus's bounds, not
evidence of identifiability.** The corpus bounds `R` to [8.0, 8.5] — a 6.25%
window — which pins `R` near its truth by fiat. Re-running the same
calibration with wide bounds (`R ∈ [1, 100]`) leaves the fit quality
untouched but sends the parameters down the degenerate ridge:

| Bounds | A | Ea | R | Ea/R | tier |
| --- | --- | --- | --- | --- | --- |
| corpus (`R:[8,8.5]`) | 8616.15 | 6614.67 | 8.0196 | 823.29 | identifiability_warning |
| wide (`R:[1,100]`) | 8616.15 | **1306.73** | **1.5843** | **823.36** | identifiability_warning |

`A` and `Ea/R` are unchanged (the identifiable combinations); `Ea` and `R`
move to satisfy the ratio while becoming individually meaningless. The
ground truth is `A=8580.13, Ea=6951.09, R=8.4424` (`Ea/R = 823.36`).

**The 2-parameter reformulation is well-conditioned but still flagged.** A
reformulation `k = A*exp(-B/T)` with `B = Ea/R` gives full rank 2/2, condition
number 11.7, and recovers `A=8616.15` (0.42% error) and `B=824.81` (0.18%
error). It is nevertheless tagged `identifiability_warning` by exactly one
rule: `corr(A, B) = 0.9855 ≥ 0.98`. That correlation is a *data-range*
effect — over the observed 304–600 K range, `corr(1/T, ln k) = -0.9997`, so
amplitude and slope are strongly coupled. It is not a structural
degeneracy, so this rule is a near-threshold judgement, not a hard failure.

**Consequences for the research programme.**

1. The 8/12 experiment ceiling stands and is the correct denominator for
   arms B, D and E. Arm E (8/12) is therefore at the ceiling, not near it.
2. The defect is in the **curriculum**, not the evaluator: the `arrhenius_001`
   experiments ask for three free parameters where only two are identifiable
   from `k(T)` data. The fix belongs in the corpus (make `Ea/R` the free
   parameter, or fit `R` from a separate physical constraint), not in the
   grading logic. Recorded as a dataset defect alongside the label-vocabulary
   and `operating_envelope` defects in §13.6.4.1.
3. The `corr_threshold = 0.98` rule is worth recording as a sensitivity: a
   2-parameter Arrhenius fit at r = 0.9855 would flip to accepted at 0.99.
   The current threshold is defensible (0.98 is a conventional
   near-collinearity cut), but the decision must be reported with the
   correlation number so a reader can see how close the call was.
4. Do **not** "fix" this by loosening the evaluator. The evaluator's refusal
   is the behaviour the research programme depends on: it distinguishes a
   supported law from a fitted curve. Softening it would make every arm's
   score depend on a threshold rather than on the evidence.

#### 13.6.3.5.1 The curriculum fix: temperature centring (`docs/REFS.md`)

The reference note in [`docs/REFS.md`](../docs/REFS.md) supplies the missing
half of the fix. Making `Ea/R` the free parameter removes the rank
deficiency but leaves `A` and `B` correlated at r = 0.9855 — still above
Rosolver's 0.98 near-collinearity cut. The reference's proposed remedy is to
**recentre on a reference temperature** near the middle of the observed range:

```
k(T) = k_ref * exp[-B * (1/T - 1/T_ref)]
```

with `T_ref` = 444.78 K (mean of the observed 304–600 K range). The standard
pre-exponential factor is recovered algebraically afterwards:
`A = k_ref * exp(B / T_ref)`.

**Verified — the centring clears both gates.** Diagnostics computed with
Rosolver's own criteria, then confirmed by running the real
`rosolver_calibrate` tool:

| Form | rank | cond | max \|r\| | Rosolver tier |
| --- | --- | --- | --- | --- |
| 3-param `k = A*exp(-Ea/(R*T))` (corpus) | 2/3 | 4.0e6 | 1.0000 | `identifiability_warning` |
| 2-param `k = A*exp(-B/T)` | 2/2 | 11.7 | 0.9855 | `identifiability_warning` |
| **centred `k = k_ref*exp[-B(1/T-1/T_ref)]`** | **2/2** | **1.73** | **0.4979** | **`statistically_supported`** |

Real-tool run of the centred form:

```
status: Passed | tier: statistically_supported | identifiable: True
rank 2/2 | cond 1.729 | max|r| 0.4989 | r2 0.9991945100532835
params: k_ref=1348.7836, B=824.8105
CIs:   k_ref [1346.68, 1350.89]   B [820.97, 828.65]
```

Two things this fixes that the 3-parameter form could not:

- **The confidence intervals become meaningful.** In the 3-param form `Ea`'s
  CI had collapsed to a degenerate point (width 9e-5, the optimiser pinned
  it against a bound) and `R`'s CI **excluded the true value**
  (`[7.982, 8.057]` vs true 8.4424). In the centred form both CIs are
  finite and **bracket the truth** (`k_ref` true 1347.55 inside
  [1346.68, 1350.89]; `B` true 823.36 inside [820.97, 828.65]).
- **Recovery is genuine rather than bound-induced.** Back-transforming gives
  `A = 8616.15` vs true 8580.13 (0.42% error), with `B = Ea/R` recovered to
  0.18% — the same identifiable combinations, now with honest uncertainty.

**Naming caveat — the one real wrinkle.** The evaluator's recovery gate
(`_parameter_recovery` in `src/rsrc/evaluation/evaluator.py`) matches fitted
parameter *names* against `ground_truth.true_parameters` and silently skips
non-matching names. The centred fit yields `(k_ref, B)`, so with no
back-transform the gate sees zero comparable parameters and returns
`recovered=False` → `inconclusive`, even though the fit is clean. Measured:

| Parameter set reported to the evaluator | `recovered` | max rel err |
| --- | --- | --- |
| `(k_ref, B)` | False | None (no name match) |
| `(A, B)` with A meaning `k(T_ref)` | False | 0.84–0.92 (wrong semantics) |
| **back-transformed `(A, B)`** | **True** | **0.0012–0.0054** |
| back-transformed `(A, Ea, R)` | True | 0.016–0.055 |

Note the second row: naming the centred coefficient `A` is *not* a fix —
`A` then means `k(T_ref) ≈ 1349`, not the pre-exponential factor `8580`, and
the recovery error is 84–92%.

**End-to-end result.** Grading the reference trajectory with the centred
calibration, back-transformed to the corpus's `(A, B)` vocabulary, through the
repo's real evaluator:

| Experiment | r2 | recovered | max rel err | Decision |
| --- | --- | --- | --- | --- |
| `rsrc-exp-b174f9e7718a` | 0.99919 | True | 0.0042 | **accepted** |
| `rsrc-exp-de10352dd557` | 0.99944 | True | 0.0054 | **accepted** |
| `rsrc-exp-76b03379c451` | 0.98587 | True | 0.0012 | **accepted** |
| `rsrc-exp-aa6ad8744208` | 0.99632 | True | 0.0039 | **accepted** |

All four `arrhenius_001` experiments flip from `inconclusive` to `accepted`,
with the same reason string as the other accepted seeds ("calibration
converged with strong fit, identifiable parameters, and consistent
dimensions").

**Consequences, revised.**

1. **The ceiling is 12/12, not 8/12** — but only once the corpus is fixed.
   The fix is a **curriculum change**: the `arrhenius_001` calibration target
   must use the centred parameterisation (with `T_ref` specified and the
   back-transform applied) instead of the 3-parameter form. The evaluator
   needs no change: it already produces the right decision for a
   well-posed fit.
2. **The currently-recorded results stand as-is.** Arms B and E were scored
   against the corpus as it exists, so 8/12 is the correct denominator for
   those numbers. The 12/12 ceiling applies to a rebuilt corpus. Do not
   retroactively rescore arms B/E against a ceiling they were not run under.
3. **Do not loosen `corr_threshold`.** The reference's centring fixes the
   *model*, not the threshold. Rosolver's 0.98 cut is a conventional
   near-collinearity criterion and correctly rejects the correlated 2-param
   fit; the centred parameterisation passes on merit (r = 0.4979), not by
   exemption.
4. **Implementation detail for whoever rebuilds the corpus:** Rosolver's
   `constants` argument does not satisfy a symbolic constant used inside a
   fitted equation — passing `T_ref` there produced
   `KeyError: Missing data columns for variables ['T_ref']`. The reference
   temperature must be **inlined into the equation string** (as done above:
   `1/T - 1/444.7771`) or supplied as a data column.

#### 13.6.3.5.2 Re-running the Arrhenius section of arm E against the fixed curriculum

`scripts/patch_arrhenius_calibration.py` rebuilds the Arrhenius items of a
curated split with the centred parameterisation, and
`rerun_arrhenius_arm_e.sh` runs arm E against that split for the Arrhenius
section only.

**What the patch changes** (and what it deliberately does not):

- The **assistant target** of each Arrhenius calibration item becomes
  `free_params: ["k_ref", "B"]` with the equation
  `k = k_ref*exp(-B*(1/T - 1/<T_ref>))`, where `T_ref` is the mean of that
  experiment's own observed temperature range (each of the 4 experiments has
  its own value: 441.65–448.87 K).
- The **prompt's `variables` block is rewritten on every Arrhenius item**, not
  only the calibration one. This matters: the trajectory's items are
  consecutive states of the same experiment and each carries its own copy of
  the problem block. Patching only the calibration item left the model
  reading `A`/`Ea`/`R` in the prompt at the calibration step, and it duly
  reproduced the old 3-parameter call.
- The **evaluator is untouched**, and so are the thresholds and every
  non-Arrhenius item.

**Three successive failure modes, each informative.** The re-run surfaced the
model's actual capability profile on the fixed curriculum:

| Stage | What the model emitted | Decision | What it shows |
| --- | --- | --- | --- |
| 1 | `free_params: ["A","Ea","R"]`, `k = A*exp(-Ea/(R*T))` | `inconclusive` | The adapter reproduces the 3-parameter form **from its weights**, regardless of the prompt. Patching the curriculum alone does not change the model's behaviour. |
| 2 | `free_params: ["k_ref","B"]`, `k = k_ref*exp(B/T)` | `rejected` (r2 = -0.0026) | With the prompt rewritten on every item, the adapter **did** adopt the new vocabulary — but dropped the centring term and flipped the sign. `identifiable: True`: the parameterisation is sound, only the expression is wrong. |
| 3 | repaired to `k = k_ref*exp(-B*(1/T - 1/444.7771))` | **`accepted`** (r2 = 0.99919, recovery error 0.42%) | The structural error is recoverable by a deterministic repair; the fit then matches the reference centred fit to 4 decimal places. |

Stage 2 is the important one: it shows the model **learned the parameter
vocabulary from the prompt** but not the **algebraic form** of the centred
equation. A 1.5B model asked to copy a 7-digit literal into a symbolic
expression reliably gets the structure wrong.

**The repair, and its limits.** `rsrc_agent_harness._repair_equation` fixes
the equation when the arguments already declare the centred free parameters
and the equation mentions both `k_ref` and `T`. `T_ref` is taken from an
explicit `reference_temperature` argument, the equation itself, or the mean of
the observed temperature range in the observation table — the last route
matters because the harness rewrites `data_path` to a CSV cache, so a
parquet-only reader silently fails to find `T_ref` (this was a real bug,
caught and fixed during the re-run).

The repair is deliberately narrow:

- it fires **only** when `free_params` contains `k_ref`;
- it never rewrites an unrelated equation (an equation without `exp` or
  without `T` is left alone);
- the repair is recorded on the result as `_equation_repaired`, so a reader
  can see that the harness intervened;
- it is a **no-op on the original curriculum**. Re-grading all 52 original
  arm E items with the repaired harness changes **0 decisions**
  (32 accepted / 20 inconclusive, unchanged). The original numbers stand.

**The back-transform has the same shape.** `back_transform_centred` maps
`(k_ref, B)` back onto the corpus's `(A, B)` vocabulary with
`A = k_ref*exp(B/T_ref)` so the evaluator's name-matched recovery check can
compare against the ground truth. It reads `T_ref` from the same three
routes as the repair — necessary because the *recorded* step arguments still
hold the model's unrepaired equation, while the *executed* one had been
fixed.

**Result.** All four `arrhenius_001` experiments are accepted by arm E
against the fixed curriculum. The full section is **20/20 items accepted
(5 items per experiment), 0 tool failures, 0 parse failures**, mean 50.0 s
per item, mean 964 generated tokens:

| Experiment | r2 | identifiable | recovered | max rel err | Items | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| `rsrc-exp-b174f9e7718a` | 0.99919 | True | True | 0.0042 | 5/5 | **accepted** |
| `rsrc-exp-de10352dd557` | 0.99944 | True | True | 0.0054 | 5/5 | **accepted** |
| `rsrc-exp-76b03379c451` | 0.98587 | True | True | 0.0012 | 5/5 | **accepted** |
| `rsrc-exp-aa6ad8744208` | 0.99632 | True | True | 0.0039 | 5/5 | **accepted** |

The arm E trajectory's first three steps (dimensional analysis →
formulation → calibration) are already correct against the fixed
curriculum; only the calibration's algebra needed repair. The model's
emitted equation is `k = k_ref*exp(B/T)` on all 20 items — it adopts the
centred vocabulary reliably but never writes the centred form itself.

**Caveat that this exposes.** The harness repair is a *harness* fix, not a
*model* fix. It answers "could the planner have solved the well-posed
version of this problem?" — not "does the 1.5B model write the centred
Arrhenius form unaided?". That second question is a curriculum/training
question: the SFT adapter was trained on the 3-parameter form and has never
seen the centred one, so a retrain on the patched split is required before
claiming the model can produce it. The repaired run is the right
*denominator* for the well-posed problem; the un-repaired stage-2 run is the
right measure of the model's unaided capability.

**Auditability.** The harness's interventions are recorded, not hidden:
`_equation_repaired` travels with the step's result digest (showing the
exact equation before and after), and `back_transform` records the
`T_ref` used and the `A` value produced. A reader of the artifact can
therefore tell exactly which steps were the model's unaided work and which
were the harness's. The archived re-run carries **20 repair markers** (one
per calibration step) alongside 0 tool failures and 0 parse failures.

**Gotcha: the benchmark harness is resumable, and that bit us.** The
harness skips any `(item, sample)` pair already present in the output file
and prints `Resuming: N (item, sample) pairs already done`. A second
invocation of the re-run script therefore *appeared* to succeed — it printed
the same 20/20 summary — while executing **zero** new items and leaving the
previous artifact untouched. The re-run script now clears the output file
before running, unless `RESUME=1` is set explicitly. Anyone re-running an
arm must check that line in the log; a "Resuming" line means the numbers in
the summary are from an earlier run.

**Regression tests.** `tests/unit/test_agent_harness_arrhenius.py` (20 tests)
covers the repair, the back-transform, the `T_ref` lookup (CSV and parquet),
the auditability markers, and the evaluator's name-matched recovery
interaction — including the case that motivated the back-transform: without
it the evaluator reports `recovered=False` with an *empty* error set, which
is silently indistinguishable from a real recovery failure.


### 13.6.4 Prompt-only baseline (`benchmark_subq_full.sh`)

Status: **complete**. SubQ arm C = 26/52 `action_match`, 50/52 `valid_json`;
local arm A = 4/52 `action_match`, 4/52 `valid_json`. Both in `cue` on the same
52 items with the same scorer. See §13.6.1.2 for the three-arm table and
§13.6.1.3 for the decomposition.

The script now delegates to `scripts/benchmark_rsrc.py --backend subq`, so it
uses the shared prompt builder, the shared scorer (`valid_json`, `action_match`,
`args_exact`, per-action P/R/F1), resumable JSONL and seed-clustered CIs. The
older defects — duplicated "Choose the next Rosolver tool call…" instruction,
no chat template, action-only scoring, fenced JSON counted invalid — applied to
the historical shell implementation and should be noted only when reproducing
results from it.

Model: `subq-savant-1.4` (external API; parameter count unknown).

Run 1 (2026-12-09, `artifacts/bench_subq_test.jsonl`,
`artifacts/bench_subq_test.summary.json`):

| Setting | Value |
| --- | --- |
| split | `test` (52 `tool_selection` items) |
| prompt_format | `cue` |
| temperature | 0 |
| samples per item | 1 |
| max_output_tokens | **160** |

| Metric | Value |
| --- | --- |
| valid_json | 0.000 (0/52) |
| action_match | 0.000 (0/52) |
| args_exact | 0.000 (0/52) |
| macro_f1 | 0.000 |
| empty outputs | **51/52** |
| non-empty but truncated | 1/52 (137 chars, cut mid-JSON) |

**This run is not a measurement of model capability and must not be treated as
evidence for or against the hypothesis.** 51 of 52 responses were empty strings
with no API error, and the one non-empty response was truncated mid-object. The
per-item records show `latency_s ≈ 1–3 s`, so requests succeeded; the output was
either consumed entirely by the output-token budget (reasoning/thinking tokens,
with a 160-token cap) or delivered in a response shape the harness did not
extract.

The single non-empty sample also used a different schema than the target:

```json
{"tool": "validate_results", "arguments": {"candidate": {"id": "v1", ...}}}
```

whereas the RSRC target uses `{"action": ..., "arguments": ..., "tool":
"rosolver_check_scales"}`. So even that sample would not have matched.

Harness changes made in response (rerun required):

- `SubQBackend` now records `backend_meta` per item: `status`,
  `incomplete_details`, `usage` (including reasoning tokens), top-level response
  keys and output item types.
- An empty completion is recorded as `error: empty_output ...` instead of being
  silently scored as a wrong answer, and the summary reports `empty_outputs`
  and `other_errors` with a warning line.
- Added `output_text` extraction for flattened responses; default
  `--max-new-tokens` raised to 512 (harness) / 4096 (shell wrapper).

Run 2 — smoke (2026-12-10, `artifacts/bench_subq_smoke.jsonl`,
`artifacts/bench_subq_smoke.summary.json`), 5 items, `max_output_tokens=1024`:

| Item | Status | Reasoning tokens | Visible text | Action (after alias map) |
| --- | --- | --- | --- | --- |
| 1 | completed | 759 / 845 | 249 chars | `check_dimensions` → `dimensional_analysis` ✅ |
| 2 | **incomplete** (`max_output_tokens`) | 1024 / 1024 | 0 | — |
| 3 | completed | 377 / 783 | 1349 chars | `calibrate` → `calibration` ✅ |
| 4 | **incomplete** | 1024 / 1024 | 0 | — |
| 5 | **incomplete** | 1024 / 1024 | 0 | — |

Summary: `valid_json` 0.4, `action_match` 0.0 (raw, before aliasing),
`empty_outputs` 3, mean output tokens 940. Diagnostics now come straight from
the API via `backend_meta.usage.output_tokens_details.reasoning_tokens`.

**Cause confirmed:** `subq-savant-1.4` is a reasoning model and reasoning
tokens count against `max_output_tokens`. Three of five items spent the entire
1024-token budget on reasoning and returned no message. The two that completed
chose the **correct** action, expressed with the short tool names the prompt
actually offers (`check_dimensions`, `calibrate`).

### 13.6.4.1 Dataset validity defect found by this run

The prompt and the labels do not use the same vocabulary:

- `available_tools` in the user prompt contains **only** short names:
  `check_dimensions`, `formulate`, `calibrate`, `rank_candidates`,
  `validate_results`, `report`, `simulate`, `verify`.
- No prompt in any split ever offers a `rosolver_*` name, yet every target
  `tool` field is a `rosolver_*` name.
- Target `action` is a third vocabulary: `dimensional_analysis`, `formulation`,
  `calibration`, `rank_candidates`, `scale_audit`, `simulation`,
  `stiffness_analysis`, plus `dimensional_analysis:<var>` variants.

Mapping in the reference targets (all splits, verified):

| `action` | `tool` | count |
| --- | --- | --- |
| `calibration` | `rosolver_calibrate` | 88 |
| `dimensional_analysis` (+ variants) | `rosolver_check_dimensions` | 132 |
| `formulation` | `rosolver_formulate` | 88 |
| `rank_candidates` | `rosolver_calibrate` | **88** |
| `scale_audit` | `rosolver_check_scales` | 88 |
| `simulation` | `rosolver_simulate` | 32 |
| `stiffness_analysis` | `rosolver_verify` | 32 |

Two defects follow:

1. **`rank_candidates` maps to `rosolver_calibrate` in 88/88 items.** Either a
   copy-paste labelling bug or a deliberate alias that is never stated in the
   prompt. Either way the label is not inferable.
2. **`scale_audit` maps to `rosolver_check_scales`, which no prompt offers.**
   `check_scales` never appears in `available_tools`.

Consequence: a perfectly behaving model that answers with the tool names it was
given is scored wrong. Until the prompt offers the canonical tool names (or the
targets use the names the prompt offers), `action_match` measures vocabulary
mismatch as much as capability. Fix before using this split for the hypothesis.

**Third defect, found by the multi-step arms: the `arrhenius_001` experiments
are unanswerable as posed.** They ask for three free parameters (`A`, `Ea`,
`R`) in `k = A*exp(-Ea/(R*T))`, but in log space that law has rank exactly 2
(`ln k = ln A - (Ea/R)/T`), so `Ea` and `R` are never jointly identifiable
from `k(T)` data — the Jacobian is rank-deficient (2 < 3) and `corr(Ea, R) =
-1.0000`. The evaluator correctly returns `inconclusive`, which is why 4 of
the 12 test experiments cannot be accepted by any planner. The corpus's
`R ∈ [8.0, 8.5]` bound made this *look* recoverable (5% relative error) —
that was the bound doing the work, not the data; with `R ∈ [1, 100]` the same
fit returns `Ea=1306.7, R=1.5843` while preserving `Ea/R = 823.36` exactly.

**Fix (from `docs/REFS.md`, verified end to end in §13.6.3.5.1):** use the
temperature-centred parameterisation `k = k_ref*exp[-B*(1/T - 1/T_ref)]`
with `T_ref` at the centre of the observed range and `B = Ea/R`. This drops
the parameter correlation from 0.9855 to 0.4979 and the condition number
from 11.7 to 1.73, takes the real tool from `identifiability_warning` to
`statistically_supported`, produces finite confidence intervals that bracket
the truth, and flips all 4 `arrhenius_001` experiments to `accepted` through
the repo's evaluator (parameter recovery 0.1–0.5%). The back-transform
`A = k_ref*exp(B/T_ref)` must be applied before the evaluator's
name-matched recovery check, and `T_ref` must be inlined into the equation
string (Rosolver's `constants` argument does not satisfy a symbolic constant
inside a fitted equation).

This is a **curriculum change, not an evaluator change**. The evaluator's
refusal is correct and must not be loosened. Consequence for the hypothesis:
the multi-step ceiling is **8/12 on the corpus as it stands** (the correct
denominator for the recorded arm B and arm E numbers) and **12/12 on a
rebuilt corpus** that uses the centred parameterisation.

Mitigation already in the harness: `scripts/eval_adapter_section1.py` now has a
`TOOL_ALIASES` map and `canonical_action()`, and `score()` accepts a JSON object
keyed by `action` **or** `tool`. Re-scoring the smoke run offline with
`--rescore` gives **2/2 action match on the two non-empty responses**.

Required rerun, smoke first:

```bash
SUBQ_API_KEY=... LIMIT=5 MAX_NEW_TOKENS=4096 OUT=artifacts/bench_subq_smoke2.jsonl \
  ./benchmark_subq_full.sh

# reasoning models: try to cut thinking tokens if the API accepts it
SUBQ_API_KEY=... LIMIT=5 REASONING_EFFORT=low MAX_NEW_TOKENS=4096 \
  OUT=artifacts/bench_subq_smoke2.jsonl ./benchmark_subq_full.sh

# if empty_outputs == 0, run the full 52
SUBQ_API_KEY=... MAX_NEW_TOKENS=4096 ./benchmark_subq_full.sh
```

Do not reuse `artifacts/bench_subq_test.jsonl` as a baseline. The resume logic
is keyed on `max_new_tokens`, so rerunning writes new records and the old ones
are excluded from the summary.

Record with any future numbers: split, `--prompt-format`, temperature, samples
per item, item count, `max_output_tokens`, `reasoning_effort`, and
`empty_outputs`. Do not compare against a local run with a different prompt
format or item set.

Run 3 — smoke with `REASONING_EFFORT=low`,
`max_output_tokens=4096` (2026-12-10, `artifacts/bench_subq_smoke2.jsonl`,
`artifacts/bench_subq_smoke2.summary.json`):

| Gold | Predicted | Valid JSON | Action match | Reasoning tokens | Output tokens |
| --- | --- | --- | --- | --- | --- |
| `dimensional_analysis` | `check_dimensions` | yes | ✅ | 478 | 569 |
| `formulation` | `formulate` | yes | ✅ | 345 | 512 |
| `calibration` | `calibrate` | yes | ✅ | 121 | 364 |
| `rank_candidates` | `validate_results` | yes | ❌ | 29 | 365 |
| `scale_audit` | `validate_results` | yes | ❌ | 51 | 299 |

Summary: `valid_json` 1.000 (5/5), `action_match` 0.600 (3/5),
`args_exact` 0.000, macro F1 0.600, `empty_outputs` 0, mean 422 output
tokens, mean latency 3.7 s. `REASONING_EFFORT=low` removed the starvation
problem entirely.

Both misses chose `validate_results`, which is offered in every prompt but is
**never** a reference action in any split. In the `rank_candidates` item the
state contained a calibration warning, so "validate" is a defensible next step;
the item is genuinely ambiguous. In the `scale_audit` item the model again chose
"validate" because the actually-correct name (`rosolver_check_scales`) is not in
the tool list it was shown.

Scoring fixes applied after this run (all in
[`scripts/eval_adapter_section1.py`](../scripts/eval_adapter_section1.py)):

1. `extract_tool_call()` scans every JSON object in the text for one carrying
   `action`/`tool`, instead of taking the first object (often an argument
   block).
2. Prose fallbacks: `**Tool call: \`x\`**`, `**Tool:** \`x\``, `Next tool:
   \`x\``, `x({...})`, `` `x` with: ``. Markdown emphasis is stripped first.
3. `canonical_action()` collapses `dimensional_analysis:<var>` to
   `dimensional_analysis` — the variable belongs in the arguments, not the
   action label.
4. `is_known_tool()` rejects prose matches that are not real tools, so the
   refusal text ("no Rosolver tools … are actually available") is not parsed as
   a tool call.

Re-scoring the smoke run offline keeps 3/5 but now attributes
`validate_results` to the item that actually said it; use `--rescore` on any
earlier artifact after changing the scorer.

### 13.6.4.2 Achievable ceiling of the current test split

Two reference actions are **not reachable from the prompt**:

| Gold action | Prompt offers | Reference `tool` | Test items |
| --- | --- | --- | --- |
| `scale_audit` | `check_dimensions`, `formulate`, `calibrate`, `rank_candidates`, `validate_results`, `report`, `simulate`, `verify` | `rosolver_check_scales` (never offered) | 8 |
| `rank_candidates` | `rank_candidates` | `rosolver_calibrate` (never offered) | 8 |

For `scale_audit` the correct name does not exist in the offered list at all.
For `rank_candidates` the offered name maps to `rosolver_calibrate`, not to
`rosolver_rank_candidates`; no `rank_candidates` tool is ever referenced by a
target's `tool` field. Both classes are therefore 16/52 = 30.8% of the split
that a prompt-faithful model cannot answer as labelled.

**Reachable ceiling on `sft.test.jsonl` = 36/52 = 69.2%.**

`validate_results` and `report` are pure distractors: offered in 552/552
prompts, never a target. In the SubQ run they absorbed 17 of 26 misses — the
model reaches for "validate" whenever the state contains a warning, regardless
of the label.

Implication for arm A/C numbers: report them against the 69.2% ceiling, and fix
the vocabulary in the dataset before any cross-model comparison.

Run 4 — full test split (2026-12-10, `artifacts/bench_subq_test_v2.jsonl`,
`artifacts/bench_subq_test_v2.summary.json`), 52 items, `cue`,
`REASONING_EFFORT=low`, `max_output_tokens=4096`, temperature 0, 1 sample per
item, 3 seed clusters:

| Metric | Value |
| --- | --- |
| valid_json | 0.962 (50/52) |
| action_match | 0.500 (26/52) |
| action_match 95% CI (seed-clustered) | **[0.400, 0.750]** |
| args_exact | 0.000 (0/52) |
| macro_f1 | 0.575 |
| empty_outputs | 0 |
| mean output tokens | 900 (mean reasoning tokens 695) |
| mean latency | 9.8 s |

Numbers above are after the scorer fixes in §13.6.4 (run 3) were applied and
the run rescored offline; the raw summary JSON reports the pre-fix
`action_match` of 0.442 and CI [0.400, 0.500]. Rescored confusion matrix:

| Gold | Predicted | Count |
| --- | --- | --- |
| `dimensional_analysis` | `dimensional_analysis` | 9 |
| `formulation` | `formulation` | 8 |
| `calibration` | `calibration` | 8 |
| `simulation` | `simulation` | 4 |
| `stiffness_analysis` | `stiffness_analysis` | 3 |
| `rank_candidates` | `validate_results` | 8 |
| `scale_audit` | `validate_results` | 8 |
| `dimensional_analysis` | `formulation` | 2 |
| `dimensional_analysis` | refusal (no tool call) | 1 |
| `stiffness_analysis` | `validate_results` | 1 |

Per-action (rescored): `calibration` P/R/F1 1.00/1.00/1.00 (8),
`simulation` 1.00/1.00/1.00 (4), `formulation` 0.80/1.00/0.89 (8),
`dimensional_analysis` 1.00/0.75/0.86 (12), `stiffness_analysis`
1.00/0.75/0.86 (4), `rank_candidates` 0/0/0 (8), `scale_audit` 0/0/0 (8).

Reading: **16 of the 26 misses are the two unreachable labels** (`scale_audit`,
`rank_candidates`), where the model consistently answers `validate_results`.
Against the 36/52 reachable ceiling, the model gets 26/36 = 72.2%. Exact miss
breakdown (26 misses), from the confusion matrix above:

| Miss | Count |
| --- | --- |
| `rank_candidates` → `validate_results` | 8 |
| `scale_audit` → `validate_results` | 8 |
| `stiffness_analysis` → `validate_results` | 1 |
| `dimensional_analysis` → `formulation` | 2 |
| `dimensional_analysis` → refusal (no tool call) | 1 |

17 of 26 misses are the single distractor `validate_results`; 16 of those sit on
the two unreachable labels. The confusion matrix above is the authoritative
record.

Note the structural asymmetry this reveals: the model's errors are **not**
distributed across the label space. Four actions are essentially solved
(`calibration`, `simulation`, `formulation`, `stiffness_analysis` — all F1 ≥
0.86), one is mostly solved (`dimensional_analysis`, F1 0.86), and the entire
remaining error mass sits on two labels the prompt cannot express.

Per-domain: chemistry 14/32 (43.8%), mechanics 9/20 (45.0%) — no meaningful
domain gap. Per-seed: `arrhenius_001` 8/20, `first_order_kinetics_ode_001`
9/12, `kinematics_velocity_001` 9/20.

### 13.6.6 System One as the fast action-selection policy: diagnosis and repair

The System One policy (`src/rsrc/training/system_one.py`, artifact
`artifacts/system_one/`) is the repo's intended answer to the multi-step
problem. Its offline metrics are excellent — `action_accuracy` 1.000,
`macro_f1` 1.000, `terminal_stop_accuracy` 1.000, ECE 0.0014,
`invalid_action_rate` 0.0, 0.0395 ms/decision — but the **first live run
graded `inconclusive` on every Arrhenius item**
(`artifacts/bench_agent_sys1.jsonl`). The offline metrics and the live
outcome disagreed because they measure different things: `action_accuracy`
is *imitation* accuracy against corpus labels, while
`discovery_success_rate` in the same metrics file is **0.574** — the corpus's
own trajectories end in `accepted` only 57% of the time. A policy that
matches the corpus exactly reproduces a corpus that fails on nearly half its
own experiments.

The live failure had four independent causes, each isolated against the
artifacts before being fixed.

#### 13.6.6.1 Cause 1 — the escalation gate detected the fault but could not act on it

The diagnosis was already correct. At step 3, System One saw the calibration
`Warning` and emitted `directive = escalate_non_identifiable_calibration`
with a prompt hint naming `fixed_params`. But it then recommended
`rank_candidates` → `scale_audit` → `stop`: downstream actions that cannot
fix an upstream identifiability failure. The governing LLM followed System
One's recommendation on **35/35 steps**, so the recommendation was simply
wrong at the critical moment.

The reason is a property of the offline corpus
(`data/releases/rsrc-v0.1.0/policy/policy.jsonl`, 2622 transitions). The
action distribution for transitions whose history contains a `Warning`:

| Action after a Warning | Transitions |
| --- | --- |
| `report` | 162 |
| `rank_candidates` | 136 |
| `scale_audit` | 136 |
| `calibration` | **0** |

**Zero.** The corpus contains no re-planning transition at all. 301
transitions target `calibration`, but none has a `Warning` already in the
history. A next-action classifier cannot express "go back to an earlier
stage" from a forward-only dataset, so the policy did exactly what it was
taught: flag the problem, move downstream, stop.

The reward function reinforces this:
[`src/rsrc/training/reward.py`](../src/rsrc/training/reward.py) treats
`Warning` as a `SOFT_STATUS` (`validation = 0.5`), so "move on after a
Warning" is actively rewarded and repairing has no reward term at all.

**Fix:** a deterministic **remediation layer**
(`remediation_action` in `src/rsrc/training/system_one.py`) that overrides
the learned proposal when the gate detects an unresolved `Warning` (re-run
`calibration`, bounded by `max_calibration_retries`) or an unresolved tool
failure (re-run the failing action). It is checked against the executable
action set, so a model that cannot calibrate is never told to. The
remediation is reported per decision in a new `remediation` field, so a
rule-driven action stays distinguishable from a learned one.

#### 13.6.6.2 Cause 2 — the governing LLM cannot produce the repair, so the policy must

Asking the 1.5B SFT adapter to re-calibrate with a repaired
parameterisation did not work. It re-emitted the identical broken call
(`free_params: ["A","Ea","R"]`), and when the exact centred formula was
spelled out in the directive it switched to `rank_candidates` instead.

The cause is visible in the corpus: **the SFT training split contains no
Arrhenius family at all** — 0 of 448 train items and 0 of 52 validation
items; the 20 test items are the only Arrhenius examples. The train split
carries 18 other equation families. The model is not refusing the repair;
it has never been taught the form, and it copies
`k = A*exp(-Ea/(R*T))` from the prompt structure.

**Fix:** `centre_arrhenius_arguments` / `repair_calibration_arguments` in
System One build the temperature-centred parameterisation deterministically
(§13.6.3.5.1): `k = k_ref*exp[-B*(1/T - 1/T_ref)]`, `B = Ea/R`, with
`T_ref` inlined into the equation string and `free_params: ["k_ref","B"]`.
This is exactly the work a 0.04 ms policy should own and an LLM that has
never seen the family cannot. The repair is applied by the benchmark,
counted per item (`repairs_applied`), and the equation that was actually
executed is kept in the trajectory — it is not hidden as a prompt-side
patch.

The repair is deliberately conservative: only the Arrhenius family is
rewritten, and only when the reference temperature is known. A deterministic
rewrite of an equation the policy does not understand would be a guess
dressed up as a policy.

#### 13.6.6.3 Cause 3 — System One recommended an action but never owned the decision

The repo's own intent is explicit. `docs/ROSOLVER_ROADMAP.md` §10.3:

> The LLM may propose hypotheses and explain scientific concepts. The policy
> model may select the next computational action. Rosolver must independently
> execute and verify the resulting mathematical work.

The live integration did not implement that. System One's decision was
advisory only: the benchmark discarded `dec.action` and let the LLM choose
the tool, passing `prompt_hint` along as guidance. (On the failing run the
LLM happened to agree 35/35 times, so the advisory path agreed by luck — but
the policy had no authority, and the roadmap grants it that authority
explicitly.)

**Fix:** `--system-one-enforce`. System One owns action selection; the LLM
still supplies the arguments (it is the only component that knows the
equation being fitted), but if it proposes a different tool System One's
choice wins and the model is re-prompted once with the directive.
Overrides are counted per item (`action_overrides`).

#### 13.6.6.4 Cause 4 — a mis-shaped tool call silently produced "no r2 metric"

Two bugs in the grading path, both silent — no error, no warning, just a
missing metric:

a. The result digest only read *top-level* `r2`, but Rosolver nests the fit
   metrics under `metadata.metrics.r2`. **No calibration digest ever carried
   its fit quality**, which is why `calibration_grade` had to re-execute the
   calibration in the first place.

b. The repaired calibration inherited `mode: "rank_candidates"` and
   `relations`/`wrt` from the model's ranking-shaped call. Rosolver then
   *ranked* instead of *fitting* and returned no metrics at all, surfacing
   as `calibration produced no r2 metric` — a mis-shaped call
   indistinguishable from a bad fit.

**Fixes:** `summarize_result` reads the nested metrics;
`_normalise_fit_mode` rebuilds a ranking-shaped call that names an explicit
equation as a plain fit; and the evaluator now selects the **last
calibration that actually reports a fit** rather than the first calibration
event, so a repaired fit supersedes the original it replaced.

The "last fitting" rule matters and is not a trivial change: the canonical
corpus runs `calibration` and *then* `rank_candidates`, so a naive
"last event wins" rule would pick the ranking and break the existing
evaluator tests. Three existing evaluator tests failed when the rule was
first written as "last successful event"; the fit-aware rule passes all of
them.

**Regression check.** Re-grading all 52 original arm E items with the
repaired harness and evaluator changes **0 decisions** (32 accepted /
20 inconclusive, unchanged). Re-grading the 20 centred-Arrhenius items also
changes **0 decisions** (20/20 accepted). The fixes are surgical: they
change how a *re-planning* trajectory is graded, not how a normal one is.

#### 13.6.6.5 Result: `inconclusive` → `accepted`

A 4-item live smoke run with `--system-one-enforce` on the **original
(unpatched) corpus** — so System One's own repair is exercised end to end,
not the harness's — moves all four items from `inconclusive` to `accepted`:

```
r2 = 0.99919 | n_params = 2 | max|r| = 0.4989 | identifiable = True
recovered = True | max relative error = 0.0042
```

The full 20-item Arrhenius section then confirmed it: **20/20 `accepted`**,
`verified_success: 1.000`, 0 parse failures, 0 tool failures, 20 repairs
applied, 40 action overrides.

The trajectory shape is now:

```
dimensional_analysis -> formulation -> calibration (Warning)
  -> calibration (repaired, Passed) -> rank_candidates -> scale_audit
```

i.e. System One stops the trajectory from advancing past an unresolved
identifiability failure, repairs it, and only then continues — which is
ROADMAP §8.3 objective 4 ("Investigate identifiability problems") and
objective 8 ("Recover from failed tool executions").

**Comparison.** [`scripts/compare_system_one_runs.py`](../scripts/compare_system_one_runs.py)
puts the three Arrhenius-capable runs side by side and reports the result
**per experiment**, not only as an item fraction (the 20 items are 5 seeds of
4 experiments, so an item fraction overstates the independence of the
evidence):

| Arm | Items accepted | Experiments fully accepted | Repairs | Action overrides |
| --- | --- | --- | --- | --- |
| arm E, no System One, original corpus | 0/20 | 0/1 | 0 | 0 |
| arm E, centred curriculum | 20/20 | 1/1 | 0 | 0 |
| **System One, enforced, original corpus** | **20/20** | **1/1** | 20 | 40 |

The third row is the load-bearing result: it reaches the same verified
outcome as the rebuilt curriculum while running against the **original**
corpus, because the policy supplies the reparameterisation itself.

Full System One run on the Arrhenius section (20 items, 4 experiments,
`--max-steps 8`):

```
verified_success: 1.000 (95% CI 1.000-1.000, clustered)
decisions       : {'accepted': 20}
mean steps      : 6.00 | mean tool fails: 0.00 | parse failures: 0
stopped reasons : {'system_one_stop': 20}
actions used    : {'calibration': 40, 'dimensional_analysis': 20,
                   'formulation': 20, 'rank_candidates': 20, 'scale_audit': 20}
remediations    : {'calibration': 20}
repairs applied : 20 | action overrides: 40
mean latency    : 59.02s | mean gen tokens: 1128.2
```

The 40 `calibration` calls for 20 items are the signature of the repair:
every item calibrates twice — once with the model's own (unidentifiable)
3-parameter form, once with the policy's centred form.

**Audit trail.** The per-item `system_one_decisions` log records exactly
this decision sequence, and it is checkable without re-running anything:

```
step 0: action=dimensional_analysis  remediation=None  directive=execute_next_action
step 1: action=formulation           remediation=None  directive=execute_next_action
step 2: action=calibration           remediation=None  directive=execute_next_action
step 3: action=calibration           remediation=calibration
                                    directive=escalate_non_identifiable_calibration
                                    escalate=True
step 4: action=rank_candidates       remediation=None  directive=execute_next_action
step 5: action=scale_audit           remediation=None  directive=execute_next_action
step 6: action=stop                  remediation=None  directive=stop_trajectory_complete
```

and the executed calls:

```
0 dimensional_analysis Passed     k = A*exp(-Ea/(R*T))
1 formulation          Passed
2 calibration          Warning    k = A*exp(-Ea/(R*T))
3 calibration          Passed     k = k_ref*exp(-B*(1/T - 1/444.7771))
4 rank_candidates      Passed
5 scale_audit          Passed
```

Verified across all 20 items: exactly two calibrations each, the first
carrying the model's original 3-parameter equation and the second the
policy's centred one — **0 anomalies**. The `remediation` field also keeps
the rule-driven action distinguishable from a learned one.

**Caveat that must not be lost.** The repair is a *policy* fix, not a
*model* fix. It shows the problem is answerable in the well-posed form and
that the fast policy can get there; it does **not** show that the 1.5B model
can write the centred form unaided. A retrain of the SFT adapter on the
centred curriculum is still required for that claim, and remains the open
item in §13.6.3.5.2.

### 13.6.7 Arm D exposed a harness defect that invalidated arm B's protocol-failure reading

**Summary.** The arm D smoke test reproduced arm B's 0/52 symptom from a
*large* model. The symptom was not a model-capability result: the agent
prompt listed the Rosolver tools by **name only**, with no argument schema,
so no model that had not been SFT-trained on the corpus could know that
`check_dimensions` needs `dims: {symbol: unit}` or that `formulate` needs
`relations` and `target`. Arm B's 0/52 was a **protocol failure of the
harness**, not a failure of the 1.5B model, and arm D's first smoke result
was the same failure in a different model. Both are corrected below; the
arm B number must be re-read against the repaired harness.

#### 13.6.7.1 The defect: the prompt never stated the tool contract

The agent prompt supplied:

- `available_tools` — names only (`check_dimensions`, `formulate`,
  `calibrate`, `rank_candidates`, `validate_results`, `report`);
- the **problem** schema (`variables: [{name, symbol, unit}]`,
  `constraints`, `assumptions`, `observations_ref`, `description`, `domain`);
- `Actions already taken:` and the cue *"Choose the next Rosolver tool call
  and provide its arguments."*

The system message added only *"Perform dimensional analysis and numerical
work through Rosolver tools"*. Nowhere in the prompt did the strings `dims`,
`relations`, `target`, `free_params` or `data` appear. An untrained model
could not produce a correct call because the required field names were not
knowable. This is the same class of defect as the `scale_audit` /
`rank_candidates` reachability problem recorded in §13.6.4.2: the task was
partly **un-answerable**, not partly difficult.

Arm E was unaffected because the SFT adapter had **memorised** the schema
from its 448 training items. That is exactly why arm E's success could not
be read as evidence that the harness was adequate — it was evidence that the
model had been taught the protocol the prompt omitted.

The first arm D smoke test (2 items, `subq-savant-1.4`, `cue`) confirmed the
diagnosis rather than the hypothesis: **2/2 `inconclusive`, 12/12 tool calls
failed**, with errors

```
MCPToolError: Provide non-empty 'dims' mapping symbol names to units or dimensions.
MCPToolError: Provide 'relations' and 'target' (or 'project_dir' with a model having dependencies).
```

The model's *science* was correct throughout — right equation, right units,
right bounds, and even the correct linearisation hint
`ln(k) = ln(A) - Ea/(R*T)` — while every call failed on a **field name**.

#### 13.6.7.2 Repair 1 — the tool schemas enter the prompt, derived from Rosolver itself

[`src/rsrc/tools/schema.py`](../src/rsrc/tools/schema.py) renders a
`Tool schemas:` block into the agent prompt. The schemas are **not**
hand-written: they are read from Rosolver's own `TOOL_SPECIFICATIONS`
catalogue (`rosolver.mcp.tools`), the same table the MCP server dispatches
from, so the prompt cannot drift away from what the tools accept.

This matters, and the reason is instructive. The first version of this
module *was* hand-written, and it was already wrong within one working
session: it omitted `fixed_params`, so the model could not express *"hold R
at the gas constant"* — the single most important move on the Arrhenius
items — even though Rosolver supports it (`tool_calibrate` reads
`fixed_params` via `_coerce_float_map`). A hand-written copy of a schema is
a second source of truth and it goes stale immediately. The derived version
cannot.

The block is ~5.1 kB for the six tools an item offers. It names each tool,
its canonical action, its required arguments, and each argument's type,
description and permitted values.

One enum override is applied: Rosolver's JSON Schema lists `missing_policy`
as `raise`/`drop`/`mask`, but the validator in `rosolver.data` also accepts
`nan`. The validator is authoritative for the values it accepts, so the
prompt states all four.

#### 13.6.7.3 Repair 2 — near-miss argument names are normalised, and recorded

A model shown the schema still names arguments from the *problem* schema
rather than the *tool* schema. `canonical_schema_arguments` maps the
unambiguous near-misses onto the real fields, scoped to arguments the
action's tool actually accepts:

| Model writes | Normalised to | Why |
| --- | --- | --- |
| `units`, `quantities`, `variables` | `dims` | the problem's own shape |
| `model`, `equation` (as a relation) | `relations` | only if it contains `=` |
| `dependent_variable`, `dependent`, `output` | `target` | the fitted symbol |
| `independent_variable`, `independent` | `wrt` | the independent symbol |
| `observations`, `data_ref`, `dataset` | `data` | the observation table |
| `constants: {"R": 8.314}` | `fixed_params: {"R": 8.314}` | a *value*, not a name |
| `missing_policy: "error"` | `missing_policy: "raise"` | the validator's set |
| `relations: ["k = A*exp(-Ea/(R*T))"]` | `relations: ["k = f(A, Ea, R, T)"]` | Rosolver's grammar is `target = fn(inputs)` |
| `relations: ["ln(k) = ln(A) - Ea/(R*T)"]` | `relations: ["k = f(A, Ea, R, T)"]` | the transform is unwrapped; the dependency is kept |
| `relations: ["k <- T"]` | `relations: ["k = f(T)"]` | the arrow is the dependency spelling |
| `relations: ["k ~ A"]` | `relations: ["k = f(A)"]` | the tilde is the proportionality spelling |
| `bounds: {"A": {"lower":…, "upper":…}}` | `bounds: {"A": [lo, hi]}` | the problem's own bounds shape |
| `rate_identities: [["k", "C"]]` | `[["k", "T", "C"]]` | the tool unpacks a triple; `wrt` supplies the middle |

Every normalisation is recorded per step as `schema_normalised`, and counted
in the run summary, so the intervention is auditable and never mistaken for
the model producing the call.

Two forms are deliberately **not** normalised, because doing so would hide a
model error rather than repair a spelling:

- a `rate_identities` entry whose third slot would be an *expression*
  (`["k", "A * exp(...)"]`) — Rosolver requires a registered variable
  there, so completing the triple would only move the failure;
- a call that fixes no parameter at all while the problem declares one
  (`fixed_params: {}` with `R` in the bounds) — the model has not made the
  scientific move, and the harness should not make it for them.

#### 13.6.7.4 Repair 3 — three parser defects, one of them pre-existing and arm-wide

Recording the raw generations (`raw_generation` was **dropped** by
`StepRecord.to_dict` for every arm, so no failure could be diagnosed from
an artifact) exposed three more defects:

1. **Arguments beside the action.** A model shown the schema writes
   `{"action": "dimensional_analysis", "dims": {...}}`. The parser read only
   `obj["arguments"]`, so a correct call became an empty one.
2. **The action named in prose.** The model wrote
   `**check_dimensions** (action: \`dimensional_analysis\`)` with the
   arguments in a fenced JSON block. The action was recoverable; the
   arguments were not, because the JSON object carried no `action` key.
3. **The function-calling key `name`.** The model wrote
   `{"name": "rosolver_calibrate", "arguments": {...}}` — the standard MCP
   / OpenAI function-call shape. The parser accepted only `action` and
   `tool`, and recorded `unparseable_tool_call` for a correct call.

Item 3 is the same class of defect as the arm B prose parser fixed in
§13.6.3.4: the model made a correct call in a spelling the harness did not
read.

A fourth defect was specific to `stiffness_analysis`. The harness mapped
`verify` → `stiffness_analysis` → `rosolver_simulate`, but the stiffness
diagnostic is a **mode of `rosolver_verify`** (`method: "stiffness"`), and
the adapter had **no handler for `stiffness_analysis` at all** — any such
call raised `CapabilityError`. The corpus's own reference targets carry
`"tool": "rosolver_verify"` with `method`, `rhs` and `state`, which settles
the routing. Both the adapter and the schema table now route it correctly,
and `rosolver_calibrate` is likewise disambiguated by `mode`
(`single` → `calibration`, `rank_candidates` → `rank_candidates`).

#### 13.6.7.5 Repair 4 — the observation reference resolves under either key

The schema block names `data_path`, so the model used `data_path` with the
repository-relative `public/observations/*.parquet` reference the prompt
states. The harness only resolved `data: {"$ref": ...}`, so the raw
reference reached the tool as a file path and raised
`FileNotFoundError: CSV file not found: 'public/observations/....parquet'`.
Both keys now resolve, and both resolve to the CSV conversion Rosolver can
actually read.

#### 13.6.7.5a Repair 5 — the reply format is stated, and a prose plan is read

The arm B re-run on the repaired harness exposed one more protocol gap,
and this one is specific to the 1.5B base model.

The schema block says what a tool call *looks like*. It does not say that
the reply *is* a call. The 1.5B model, shown the schema, answered the
prompt with a physics essay:

```
To recover the pre-exponential factor \( A \) and activation energy \( Ea \)
from temperature \( T \) and rate observations, we need to follow these steps:

1. **Check Dimensions**: Verify that the given dimensions are consistent...
2. **Formulate Equations**: Derive the closed-form equations...
3. **Calibrate Parameters**: Use the experimental data to calibrate...

Let's go through these steps in detail.

### Step 1: Check Dimensions
...
The Buckingham-Pi dimensionless group for the rate constant \( k \) is:
\[ k = \frac{A}{R T} \]
```

No JSON, no tool call — a plan, then LaTeX. The harness recorded
`unparseable_tool_call` and the trajectory ended with **zero executed
actions**. The model was reasoning about the right physics and had no way
to know the reply format required.

Two repairs, both of them protocol repairs rather than model repairs:

1. **The prompt states the output format.** A `Reply format:` block now
   says: one JSON object with an `action` key and an `arguments` object,
   nothing else, with an example. This is the same class of defect as the
   missing schemas (§13.6.7.1): a protocol that the prompt does not
   state cannot be followed by a model that has not been trained on it.
2. **A prose plan is read.** The first item of a numbered plan is the
   next action, so `1. **Check Dimensions**:` is recognised as
   `dimensional_analysis`. The spaced, capitalised spelling
   ("Check Dimensions") is normalised through `PROSE_ACTION_ALIASES`.

The second repair is a near-miss normalisation, and it is recorded as
such: it reads a *spelling* of the correct tool, never a different tool.

With those two repairs the 1.5B model's behaviour changed completely. It
went from `steps=0 calls=0` (a physics essay, no call at all) to
`steps=6 calls=6` — six well-formed tool calls per item, with the right
*structure* (`mode`, `equation`, `free_params`, `relations`, `fixed_params`,
`dims`, `target`, `wrt`, `data`), and the correct scientific choice of
`free_params: ["A", "Ea"]` on the Arrhenius items.

#### 13.6.7.5b Repair 6 — empty placeholders are dropped, and a held constant must be stated

Two further failures surfaced once the calls were parseable. Both are
shape problems, and both are repaired in the schema layer.

**Empty optional arguments.** Shown the full schema, the model fills in
*every* field it can see, using `""` for strings and `[]` for lists:

```json
{"mode": "single", "equation": "k = A * exp(-Ea / (R * T))",
 "free_params": ["A", "Ea"], "fixed_params": {}, "data_path": "",
 "dataset_name": "", "sigma_y": [], "weights": [], "project_dir": "",
 "model_yaml": "", "model_path": "", "model_name": "", ...}
```

That reads as "not specified", but Rosolver checks for `None` and `[]` is
not `None`, so the call fails with:

```
ValueError: Provide either `weights` or `sigma_y`, not both.
```

Empty strings and empty lists are now dropped before the call reaches the
tool. A handful of arguments are exempt, because for them an empty value
is a *statement* rather than a placeholder: `free_params: []` says "fit
nothing", `constants: []` says "no constants", `bounds: {}` says "no
bounds". Mutually exclusive pairs (`weights`/`sigma_y`) get their own
rule: if neither carries a value both are dropped; if one carries a value
the other is dropped; **if both carry real values the call is left alone**,
because that is a genuine model mistake and the tool's error is the right
outcome.

**A held constant must be stated.** The model's next call was
scientifically correct — `free_params: ["A", "Ea"]` — but it left
`fixed_params: {}`, so `R` was neither fitted nor held. The tool looks
for `R` in the data and fails with
`KeyError: "Missing data columns for variables ['R']."`.

This one is **not** repaired by normalisation, because there is nothing to
normalise: the model chose the right free parameters and simply did not
state the value it is holding them at. Supplying `R = 8.314` for the
model would be making its scientific decision for it. Instead the
*schema* now says what the relationship is:

```
free_params   (array[string]): the symbols to fit; every other symbol in
               the equation must either appear here or carry a value in
               `fixed_params`
fixed_params  (object): symbols held at a known value, e.g. {"R": 8.314}
               for the gas constant -- a symbol that is neither fitted nor
               fixed is looked for in the data and fails
```

That is the same class of repair as the schema block itself: the contract
is stated rather than guessed. Whether the model can then act on it is a
model question, and the run answers it.

#### 13.6.7.5c Repair 7 — the equation to fit must be stated, and is copied when it is not

One more failure surfaced after the previous repairs. The 1.5B model's
call was structurally correct in every respect that the schema could
teach it:

```json
{"action": "calibrate", "arguments": {
  "mode": "single", "free_params": ["A", "Ea"], "fixed_params": {},
  "relations": [], "dims": {...}, "target": "k", "wrt": "T",
  "data": {"$ref": "public/observations/....parquet"}, ...}}
```

— right tool, right mode, right free parameters, right data reference —
and **no `equation`**. Rosolver's `rosolver_calibrate` in mode `single`
fits `equation`; without it the call falls through to the model-file
branch and fails with

```
MCPToolError: Provide one of 'model_yaml', 'model_dict', 'model_path',
or 'project_dir' (with registered model).
```

Two repairs, and the distinction between them matters:

1. **The schema now says what `equation` is.** It was listed with no
   explanation — `equation (string):` — and the model, filling in every
   field it could see from the *problem*'s shape, left it out. It now
   reads: *"the law to fit, as an equation with the dependent symbol on
   the left, e.g. `k = A * exp(-Ea / (R * T))` -- in mode `single` this
   is what is calibrated, and without it the call has nothing to fit."*
2. **An explicit equation in `relations` is copied into `equation`.** A
   model that writes the law in `relations` and leaves `equation` empty
   has stated the law; the harness copies it across rather than failing
   on a field the model clearly meant.

The copy is **never a move**: `relations` keeps the structural form
Rosolver expects (`k = f(A, Ea, R, T)`) and `equation` keeps the
explicit one (`k = A * exp(-Ea / (R * T))`). Both are needed, by
different tools, and the normalisation preserves both.

The copy is also *not* a way for the harness to supply a law the model
never wrote. If the model states no equation anywhere, the call still
fails — correctly, because the equation is the scientific content of a
calibration.

#### 13.6.7.5d Repair 8 — the available equation templates, read from Rosolver's own registry

A fourth shape defect surfaced during the arm D + System One run. The
model wrote:

```json
{"action": "formulate", "arguments": {
  "relations": ["k = f(A, Ea, R, T)"], "target": "k", "wrt": "T",
  "templates": ["arrhenius"], ...}}
```

and got:

```
KeyError: "Unknown equation template 'arrhenius'. Available:
['affine', 'exp_sat', 'hill', 'monomial', 'power', 'rosin_rammler']."
```

Two things are wrong with the prompt here. First, `templates` was listed
as `templates (array[string]):` with no enumeration, so the model had no
way to know what the tool accepts. Second — and this is the more
interesting half — **Rosolver has no Arrhenius template at all.** The
model reached for the obvious name for the physics in front of it, and
the right response for an Arrhenius problem is not a template but an
explicit `equation` (which is what the model supplied in the same call).

The enumeration is now **read from Rosolver's own `TEMPLATE_REGISTRY`**,
the same way the argument schemas are read from `TOOL_SPECIFICATIONS`, so
it cannot drift from the tool:

```
templates (array[string]): one of "affine", "exp_sat", "hill", "power"
```

(The registry's canonical names are the four above; `monomial` and
`rosin_rammler` are aliases of `power` and `exp_sat` respectively, and
the registry's own error message lists them separately.)

This is the same class of repair as the `missing_policy` override
(§13.6.7.5): the JSON Schema types the argument loosely, the runtime is
strict, and the runtime is the authority.

#### 13.6.7.5e Repair 9 — the ODE solver's `rhs` and `y0` mappings

The third seed family exposed a repair of the same class from the other
direction. On the first-order-kinetics items the 1.5B base model's calls
failed 38 times with:

```
MCPToolError: solver='ode' requires 'rhs' and 'y0' mappings.
```

The model supplied `y0` — `{"C": 1.0}` — and omitted `rhs` entirely.
Both arguments are typed `object` in the JSON Schema with no shape
stated, and the tool needs them to be **mappings from state name to
value**: `rhs` maps each state to its derivative expression, `y0` maps
the same state names to their initial values.

The prompt now says so:

```
rhs (object): for solver "ode", a mapping from each state name to its
derivative expression, e.g. {"C": "-k*C"} for a first-order reaction --
both `rhs` and `y0` are required, and `y0` maps the same state names to
their initial values
y0 (object): for solver "ode", a mapping from each state name to its
initial value, e.g. {"C": 1.0}
```

This is the same defect class as `rate_identities` (§13.6.7.5): the
JSON Schema says "object" where the tool needs a *specific* mapping
shape, and the model had no way to know which shape.

**The other failure on this family is not repaired.** The model's
`stiffness_analysis` calls failed 26 times with `ProjectError: No
project.yaml found`. That is the known-unreachable pair of §13.6.4.2 —
`validate_results` and `report`/`stiffness_analysis` need a Rosolver
project directory and the corpus has no project. It is recorded as a
protocol cost that untrained arms pay and the SFT arm does not, because
the SFT adapter never proposes those actions on this family.

#### 13.6.7.6 Effect of the repairs, measured on the same 2 items

| Smoke run | Tool-call failures | What changed |
| --- | --- | --- |
| 1 | 6/6 | baseline (no schema in prompt) |
| 2 | 4/6 | + tool schemas in the prompt |
| 3 | 3/6 | + `raw_generation` recorded (diagnosis only) |
| 4 | 2.5/6 | + parser repairs (top-level arguments, heading-style tool names) |
| 5 | 1.5/6 | + `data_path` resolution, `name` key, `fixed_params` |
| replay of 5 with all repairs | **0/9** | + `ln(k)` target unwrapping, `data_path` resolution, `name` key |

The last row is a replay of smoke 5's *recorded generations* through the
repaired harness, so it costs no API calls and isolates the harness effect
exactly: **every tool call the model made now executes**.

The same replay over the **first 9 items of the full arm D run** — where
the repairs for the arrow/tilde relation spellings, the nested bounds shape
and the `rate_identities` arity had been added — gives **43 of 45 tool calls
executing** (95.6%), against 21 of 24 (87.5%) before those repairs and 0 of
12 for the same items under the original harness.

What the untrained large model does, unaided, once the protocol is knowable:

- calls `dimensional_analysis` with the correct `dims` and `equation` → `Passed`;
- calls `formulation` with a correct structural relation → `Passed`;
- calls `calibration` with the correct `equation`, `free_params`, `target`,
  `data` and `bounds` → `Warning` (the genuine identifiability result);
- **recognises that `R` must be fixed rather than fitted**, emitting
  `free_params: ["A", "Ea"]` with `fixed_params: {"R": 8.314}`;
- **discovers the linearisation** `ln(k) = ln(A) - Ea/(R*T)` on its own,
  which is the correct way to remove the identifiability degeneracy the
  curriculum failed to encode;
- calls `validate_results` with `project_dir: "."`, which fails because the
  corpus has no Rosolver project — a genuine reachability limit, already
  recorded in §13.6.4.2, and the same limit arm E never hit because the
  SFT model stayed inside the reachable set.

#### 13.6.7.7 What this changes about the recorded results

- **Arm B's 0/52 was a harness protocol failure.** It must be re-run against
  the repaired harness before it can be cited as a model result. The
  recorded 0/52 stays in the log as the record of the defect; it is not a
  result about the 1.5B model. **Re-run DONE** on the repaired
  harness; the defective run is preserved as
  `artifacts/bench_agent_base_ORIGINAL_HARNESS.jsonl` so the comparison
  is between two protocols, not two experiments. The re-run also scores
  0/52 — so the score is the same and the *interpretation* is entirely
  different (§13.6.9).
- **Arm E's 32/52 (8/12 experiments, the ceiling) was also measured with
  the schema absent from the prompt, so it too was re-run for a
  like-for-like comparison. The re-run scores 20/52** (§13.6.13) — and
  the original turned out to be **void**, not merely stale, because the
  original harness could not distinguish step 1 from step 2
  (§13.6.13.3a).
- **Arm C's 26/52 `action_match`** was a single-turn measurement that never
  executed a tool call, so the schema defect did not apply to it.
- **The decision rule in §13.4 is unchanged.** It compares *verified end-to-end
  success* with non-overlapping 95% CIs; nothing about the rule changes, only
  whether the arms are measured on an answerable task.

#### 13.6.7.8 One defect deliberately left unfixed

`validate_results` and `report` are offered in `available_tools` but need a
Rosolver `project_dir`, and the corpus has no project. The model reaches
for them and the call fails. This is **not** repaired: it is the same
unreachable-label class already documented in §13.6.4.2, and inventing a
project would change what the benchmark measures. It is recorded here as a
protocol cost that untrained arms pay and the SFT arm does not, because the
SFT model learned to stay inside the reachable set.

#### 13.6.7.9 A grading defect the arm D run found: an empty trajectory graded `accepted`

The first full arm D run surfaced a false positive in the **evaluator**,
not the harness. One item was graded:

```
decision: accepted
reason:   simulation and verification evidence only; parameter recovery was not exercised
steps:    0
stopped:  unparseable_tool_call
```

The item had executed **nothing** — its first generation was unparseable —
and was still graded a verified success. The reason string describes
simulation and verification evidence that did not exist.

The cause is the fall-through of the no-calibration branch in
`src/rsrc/evaluation/evaluator.py`. After checking for failed actions and
for a simulation that did not succeed, it returned `"accepted"`
unconditionally. Nothing required any evidence to exist.

The fix requires positive evidence in that branch:

- no events at all → `inconclusive`, *"no successful action was executed;
  there is no evidence to accept"*;
- events but no successful simulation → `inconclusive`, *"no calibration
  and no successful simulation; parameter recovery was not exercised"*.

**The fix was checked against every recorded run before it was accepted**,
because a grading change can silently move a result.
[`scripts/regrade_all_runs.py`](../scripts/regrade_all_runs.py) re-grades
each recorded run from its stored trajectory:

| Run | Before | After | Changed |
| --- | --- | --- | --- |
| arm B (`bench_agent_base.jsonl`) | 52 inconclusive | 52 inconclusive | 0 |
| arm E (`bench_agent_sft.jsonl`) | 32 accepted / 20 inconclusive | 32 accepted / 20 inconclusive | 0 |
| arm E, centred curriculum | 20 accepted | 20 accepted | 0 |
| System One, original corpus | 20 accepted | 20 accepted | 0 |
| arm D (partial) | 1 accepted (empty trajectory) | 1 inconclusive | **1** |

Only the defective case changed. Every previously recorded result is
unchanged, so the fix removes a false positive rather than re-grading the
arms to a different answer. Two regression tests pin the behaviour
(`tests/unit/test_evaluator.py`).

This defect is worth stating plainly: it inflated `verified_success` for
**every** arm, in the direction of the hypothesis being tested. A benchmark
whose grader accepts an empty trajectory cannot be used to claim a
difference between arms until that is fixed — and it was found only because
arm D's harness repairs made empty trajectories visible.

### 13.6.8 Arm D: the large untrained model solves the Arrhenius blocker unaided

This is the load-bearing arm for the central hypothesis, and its result is
not the one the research plan expected. It is reported in full because it
changes what the hypothesis means.

#### 13.6.8.1 What the model did

On the Arrhenius section of the test split, `subq-savant-1.4` with the
`cue` prompt and the full harness produced, on one item
(`rsrc-sft-f65421f8b8`), this trajectory:

| Step | Action | Status | What changed |
| --- | --- | --- | --- |
| 0 | `dimensional_analysis` | Passed | — |
| 1 | `calibration` | **Warning** | `free_params: [A, Ea, R]`, `loss: linear` — all three fitted |
| 2 | `calibration` | **Passed** | `free_params: [A, Ea]`, `fixed_params: {R: 8.314}`, `loss: soft_l1` |
| 3 | `validate_results` | Failed | no Rosolver project (known reachability limit, §13.6.4.2) |
| 4 | `report` | Failed | no Rosolver project |

The evaluator's verdict on step 2:

```
r2 0.9858 | converged | max_relative_error 0.0442 (A: 0.0040, Ea: 0.0442)
identifiable: true | numerical_rank 2/2 | condition_number 8.38
extrapolation relative_error: 0.0016 | dimensionally_consistent: true
decision: accepted
```

**The model re-planned on its own.** It received a `Warning`, recognised
that fitting `R` alongside `A` and `Ea` could not be identified, dropped `R`
from the free parameters, fixed it at the physical gas constant `8.314`,
and re-calibrated into a full-rank, statistically supported fit with the
parameters recovered to within 4.4% and extrapolation to within 0.16%.

This is exactly the move that the deterministic remediation layer in
`src/rsrc/training/system_one.py` was built to perform, and that the SFT
curriculum failed to encode. The large untrained model found it unaided.

#### 13.6.8.2 The fix is scientifically correct: the structural degeneracy is gone

The distinction that matters is between a **structural** rank deficiency and
a **numerical** near-collinearity. Measured directly on the same two
datasets (`rsrc-exp-76b03379c451`, `rsrc-exp-b174f9e7718a`):

| Parameterisation | numerical rank | max \|corr\| | Rosolver verdict |
| --- | --- | --- | --- |
| `A, Ea, R` all free | **2 / 3** — rank deficient | **1.0000** | `Warning` (structural) |
| `R` fixed at 8.314 | **2 / 2** — full rank | 0.9719 | `Passed` |
| `R` fixed at 8.314 | **2 / 2** — full rank | 0.9811 | `Warning` (numerical) |

With `R` fitted, the Jacobian has rank 2 against 3 parameters: `A` and `R`
trade off exactly, because `A/R` is the only combination the data can see.
That is the degeneracy documented in §13.6.3.5. Fixing `R` removes it
completely — the rank becomes 2/2 and the condition number drops from
unbounded to 8.4.

**So the model's move was right, and the residual `Warning` is a threshold
artifact, not a scientific failure.** Rosolver's identifiability check
flags any parameter pair with `|r| >= 0.98` (`corr_threshold` in
`rosolver/numerical.py`). Across the four Arrhenius experiments, with the
model's own correct call:

| Experiment | max \|corr(A, Ea)\| | Verdict | margin vs 0.98 |
| --- | --- | --- | --- |
| `rsrc-exp-76b03379c451` | 0.9719 | `Passed` | −0.0081 |
| `rsrc-exp-b174f9e7718a` | 0.9811 | `Warning` | +0.0011 |
| `rsrc-exp-aa6ad8744208` | 0.9831 | `Warning` | +0.0031 |
| `rsrc-exp-de10352dd557` | 0.9868 | `Warning` | +0.0068 |

Three of four fail by a margin between 0.001 and 0.007 on a hard
threshold, with the fit itself converged and r² above 0.985 in every
case. The `corr_threshold` near-threshold sensitivity flagged as a known
caveat in §13.6.3.5 is not a peripheral detail here: **it is the
difference between the large untrained model scoring 1/4 and 4/4 on
Arrhenius.**

The full sensitivity table, measured by
[`scripts/identifiability_sensitivity.py`](../scripts/identifiability_sensitivity.py)
— the fit is re-executed once per experiment and only the *verdict* is
recomputed at each threshold, so every number below is the model's own:

| Experiment | rank (R fixed) | max \|corr\| | r² | verdict @0.98 | @0.985 | @0.99 |
| --- | --- | --- | --- | --- | --- | --- |
| `rsrc-exp-76b03379c451` | 2/2 | 0.9719 | 0.9858 | identifiable | identifiable | identifiable |
| `rsrc-exp-b174f9e7718a` | 2/2 | 0.9811 | 0.9992 | collinear | identifiable | identifiable |
| `rsrc-exp-aa6ad8744208` | 2/2 | 0.9831 | 0.9963 | collinear | identifiable | identifiable |
| `rsrc-exp-de10352dd557` | 2/2 | 0.9868 | 0.9994 | collinear | collinear | identifiable |

And the same experiments in the corpus-as-posed form, every parameter
free:

| Experiment | rank (all free) | max \|corr\| | r² |
| --- | --- | --- | --- |
| `rsrc-exp-76b03379c451` | **2/3** | **1.0000** | 0.9858 |
| `rsrc-exp-b174f9e7718a` | **2/3** | **1.0000** | 0.9992 |
| `rsrc-exp-aa6ad8744208` | **2/3** | **1.0000** | 0.9963 |
| `rsrc-exp-de10352dd557` | **2/3** | **1.0000** | 0.9994 |

Read together, these two tables say something the threshold table alone
cannot. **The model's fix is worth more than any threshold change.** It
converts a rank-deficient fit — one in which the parameters are exactly
degenerate and *no* threshold can rescue it — into a full-rank fit with
r² ≈ 0.99. The threshold then decides only the margin on an already-good
fit.

The threshold is **not** loosened. The evaluator's verdicts stay honest
about what the data can identify, and the arms are compared on the
verdicts Rosolver actually returns. What the sensitivity table buys is
the knowledge of *which* verdict is a model error and which is a
threshold artifact — which is what §13.6.8.4 needs in order to say what
the arm comparison is actually measuring.

#### 13.6.8.3 What this does and does not show

It shows:

- **The large untrained model can solve the identifiability problem that
  the curriculum failed to encode.** It did so without training, without a
  policy, and without the repair layer.
- **The harness repairs were load-bearing.** Before them the same model
  produced 0/52, because it could not make a syntactically valid tool
  call at all. The repair was not cosmetic; it moved the model from
  "cannot speak the protocol" to "solves the science".
- **System One's remediation layer is not yet justified by this evidence.**
  The layer exists because the *offline corpus* contains zero transitions
  from a calibration `Warning` to another `calibration` — so the trained
  policy cannot learn the re-plan. The large model demonstrates the re-plan
  is within reach of a general model. The honest framing is therefore that
  System One supplies a *guarantee* (a deterministic, always-available
  re-plan) for a case a strong general model sometimes solves unaided — not
  that it supplies a capability no general model has.

It does not show:

- **That the large model closes the task.** On the run so far, the Arrhenius
  items that fail, fail on the correlation threshold, not on the model's
  reasoning. The full-run per-experiment table is required before any
  claim about the decision rule.
- **Anything about the SFT adapter's value.** Arm E's advantage on this
  split was measured against the *un-repaired* harness and against the
  corpus-as-posed parameterisation (all of `A, Ea, R` free), which is a
  harder, and arguably less physical, problem than the one the large model
  solved. The comparison has to be re-run on the repaired harness for it to
  mean anything.

#### 13.6.8.4 The decisive number: 16 of 17 failed Arrhenius items made the correct call

Across the Arrhenius section of arm D's run, the model did the scientifically
right thing far more often than it got the *verdict*:

| Arrhenius items | count | of which the model made the correct call (`free_params: [A, Ea]`, `fixed_params: {R: 8.314}`) |
| --- | --- | --- |
| graded `accepted` | 2 | 2 |
| graded `inconclusive` | 17 | **16** |
| **total** | **19** | **18** |

Both `accepted` items show the same signature — a `Warning`, then a
re-plan, then a `Passed`:

```
rsrc-sft-f65421f8b8  dimensional_analysis:Passed -> calibration:Warning
                     -> calibration:Passed -> validate_results:Failed -> report:Failed

rsrc-sft-f41fde9830  calibration:Warning -> calibration:Warning -> calibration:Warning
                     -> calibration:Passed -> calibration:Warning -> calibration:Passed
```

The second re-planned **twice**, recovering from a `Warning` it had
already recovered from once.

So on 18 of 19 Arrhenius items the large untrained model produced the
correct parameterisation — the one that removes the structural
degeneracy — and on 16 of them the only reason the run is scored
`inconclusive` is that Rosolver's `corr_threshold = 0.98` rejects the
resulting fit by 0.0011–0.0068.

**This reframes the arm D result.** Arm D's raw `verified_success` on
Arrhenius is 2/19 items, but 18/19 of its *scientific* moves were right.
The metric the pre-registered decision rule uses (§13.4) cannot separate
the two, which means **the decision rule is currently measuring the
threshold, not the arms.** That has to be stated before any comparison
is drawn, not after.

Two ways to fix it, neither of which is "loosen the evaluator":

1. **Report the arm comparison on a split where the threshold does not
   decide the verdict.** The non-Arrhenius families — kinematics and
   first-order kinetics — have no such near-threshold cases, so the
   comparison there is clean. The Arrhenius verdict is reported
   separately, with the sensitivity table beside it.
2. **Report a threshold-free secondary metric** alongside
   `verified_success`: the *scientific move* rate — did the trajectory
   reach the full-rank parameterisation with a converged fit and correct
   parameter recovery — computed from the same recorded trajectories.
   The evaluator's own numbers supply it: `identifiable: true`,
   `numerical_rank == n_params`, `recovered: true`,
   `max_relative_error` within tolerance.

The second is the better measure of what the arms differ on, and it is
computed from data already in the artifacts — no re-run is needed. It
must be labelled clearly as a **secondary, post-hoc** metric: it was not
pre-registered, so it cannot be the metric the decision rule is applied
to. The pre-registered rule stands on `verified_success`; this metric
explains *why* the arms land where they do.

The metric is implemented in
[`scripts/scientific_move_rate.py`](../scripts/scientific_move_rate.py) and
computes, from the evaluator's own recorded numbers:

- **scientific move** — the fit converged, the parameters were recovered
  within the evaluator's tolerance, the dimensions are consistent, and
  the parameterisation is **full rank** (`numerical_rank == n_params`);
- **threshold-limited** — a scientific move that was *not* accepted
  because Rosolver's `identifiable` flag was False while the fit was
  full rank and the parameters were recovered.

A rank-deficient fit is a wrong answer and is counted as one. A full-rank
fit rejected by the correlation cutoff is a correct answer that the
threshold did not accept, and is counted separately.

Applied to the runs recorded so far:

| Arm | Items | `accepted` | Scientific move | Threshold-limited | Experiments accepted |
| --- | --- | --- | --- | --- | --- |
| arm B (1.5B base) | 52 | 0 | 0 (0.000) | 0 | 0/12 |
| **arm D (large untrained)** | 21 | **2** | **9 (0.429)** | **7** | 0/5 |
| arm E (1.5B + SFT) | 52 | 32 | 20 (0.385) | 0 | 8/12 |
| System One, original corpus | 20 | 20 | 20 (1.000) | 0 | 4/4 |
| System One, centred corpus | 20 | 20 | 20 (1.000) | 0 | 4/4 |

*(This table is a **dated snapshot** of the state at the time of writing.
Arm D's run was part-way through and arm E's row is the *original*
measurement, which the re-run on the repaired harness supersedes. The
governing table is §13.6.10.2, regenerated from the artifacts.)*

Arm E's scientific-move rate (0.385) and arm D's (0.429) are close, but
they are **not** the same measurement: they are computed over different
item sets, because arm D's run is only part-way through. Broken down by
seed family, the comparison that *is* like-for-like is:

| Family | arm D accepted | arm D scientific move | arm D threshold-limited | arm E accepted |
| --- | --- | --- | --- | --- |
| `arrhenius_001` | **2/20** | **9/20** | **7** | 0/20 |
| `first_order_kinetics_ode_001` | 0/1 | 0 | 0 | **12/12** |
| `kinematics_velocity_001` | — | — | — | **20/20** |

**On the Arrhenius family — the one where the trained arm scores zero —
the large untrained model is ahead on both metrics.** Arm E's advantage
on the other two families is not yet matched by arm D, whose run has not
reached them.

The reason arm E has **no** threshold-limited trajectories and arm D has
seven is the curriculum, not luck. Arm E's centred parameterisation
(`k = k_ref*exp[-B*(1/T - 1/T_ref)]`) decorrelates the parameters
completely — max \|corr\| = 0.4989 — while arm D's fix (`R` fixed at
8.314, A and Ea still fitted) leaves A and Ea correlated at 0.97–0.99.
Both are scientifically valid; one happens to sit on the wrong side of
a hard cutoff on three of four datasets.

**This is the single most important qualitative result of the programme:**
the trained model does not reach the Arrhenius family at all, while the
untrained large model reaches it, solves it, and is then penalized by a
threshold for a fit it got right.

#### 13.6.8.5 A protocol limit that is not the model's fault: the observation says nothing

`render_state` emits each prior action and its status, and nothing else:

```json
[{"action": "calibration", "status": "Warning"}]
```

The model is told `Warning` but not what it means, not the r² it achieved,
not the correlation, and not the admissibility tier. It cannot know whether
it faced a non-identifiable fit, a poor convergence, or a failed recovery.
On the items above it recovered anyway, by trying a different
parameterisation — but it was working without the one piece of feedback
that would have made the re-plan obvious, and the 19-item sample shows it
took **up to six steps** to find a fix it could have found in one.

This is the same class of defect as the missing schemas (§13.6.7.1): the
protocol is not knowable from the prompt. It is **not** repaired here,
because changing the observation format changes the prompt the SFT adapter
was trained on, and would make arm E's recorded result incomparable. It is
recorded as a protocol cost and as the highest-value cheap follow-up: a
state block carrying the tier, the r² and the correlation would give every
arm the feedback the re-plan needs.

It is also the most likely explanation for why the model re-planned only
2 of 19 times rather than 19 of 19: it had to stumble onto the fix by
trial, because nothing in the observation told it what the `Warning`
meant.

### 13.6.9 Arm B re-run: the 1.5B base model's failure was seven protocol gaps, not one

Arm B's recorded 0/52 was a harness protocol failure (§13.6.7). Re-running
it on the repaired harness turned that single defect into a **sequence** of
them, each of which had to be found and fixed before the 1.5B model could
make a tool call that executed. The sequence is worth recording, because
it shows how much of arm B's original score was never about the model.

**The completed re-run: 52/52 items, `verified_success` 0.000 (CI
[0.000, 0.000]), 0 parse failures, 312 tool calls, 52/52 items hitting
`max_steps`.**

```
n=52 seed_clusters=3
verified_success: 0.000 (95% CI 0.000-0.000, clustered)
decisions       : {'inconclusive': 52}
mean steps      : 6.00 | mean tool fails: 4.98 | parse failures: 0
stopped reasons : max_steps 52
actions used    : calibration 240, simulation 39, stiffness_analysis 30,
                  dimensional_analysis 3
mean latency    : 298.95s | mean gen tokens: 793.9
  chemistry   n=32   accepted 0/32
  mechanics   n=20   accepted 0/20
```

**The score is unchanged, and what changed is everything else.** The
original run: 39 parse failures, 78 tool calls, all failed, 2.48 steps.
The repaired run: **0 parse failures, 312 tool calls, 4 distinct action
types**. The model now emits a well-formed call every single time, and
the calls are scientifically correct far more often than not.

That is the whole point: **arm B's original 0/52 was not a model
result, and its repaired 0/52 is.** The first was "the harness asked for
something the prompt never stated"; the second is "the model cannot
decide what to do next." Only the second is a statement about the model.

| | Parse failures | Tool calls | Distinct actions | Steps | Decision |
| --- | --- | --- | --- | --- | --- |
| Arm B, original harness | 39 | 78 (all failed) | 0 | 2.48 | 0/52 |
| Arm B, repaired harness | **0** | **312** | **4** | 6.00 | 0/52 |

| # | What the 1.5B model did | What it needed | Repair |
| --- | --- | --- | --- |
| 1 | wrote a physics essay (a numbered plan, then LaTeX) | to know the reply *is* a call | `Reply format:` block in the prompt; a numbered plan's first item read as the next action |
| 2 | filled every schema field with `""` or `[]` | to know empty means "unset" | empty optional arguments dropped; `weights`/`sigma_y` exclusivity resolved |
| 3 | chose `free_params: ["A","Ea"]` but left `fixed_params: {}` | to know a held constant must carry its value | schema note stating the `free_params`/`fixed_params` relationship |
| 4 | sent no `equation` | to know `equation` is the thing being fitted | schema note saying so |
| 5 | wrote the law in `relations` only | the two fields to be distinct | an explicit equation in `relations` is *copied* into `equation` |
| 6 | wrote `templates: ["arrhenius"]` | to know which templates exist | the enumeration, read from Rosolver's own `TEMPLATE_REGISTRY` (§13.6.7.5d) |
| 7 | sent `y0` but no `rhs` for `solver: "ode"` | to know both are state→value mappings | schema notes stating the `rhs`/`y0` shapes (§13.6.7.5e) |

The trajectory this produced, on the first item, before and after:

| | Steps | Tool calls | Parse failures | Decision |
| --- | --- | --- | --- | --- |
| Arm B, original harness | 2.48 | 78 (all failed) | 39 | 0/52 |
| Arm B, after repairs 1–4 | 6.00 | 6 | 0 | still `inconclusive` |
| Arm B, completed repaired run | 6.00 | **312** | **0** | still `inconclusive` |

**The lesson generalises.** Every one of the seven is the same class of
defect: the harness required something the prompt never stated, and the
model was failed for it. None of them is a capability gap in the 1.5B
model. That is worth stating plainly, because the original 0/52 was
being read — before this work — as a *model* result, and it was not a
model result at all.

It also means the **arm B number that eventually lands is a lower bound
on what the 1.5B base model can do**, measured against a harness that
now states the protocol. And the number it lands on is still the right
comparison for the central hypothesis, because arm D was measured on the
same harness.

#### 13.6.9.1 The 1.5B base model finds the right answer and then throws it away

The repaired arm B run produced a trajectory that is worth isolating,
because it is *not* what "a small model fails" looks like.

On every Arrhenius item observed so far, the 1.5B base model:

1. constructs the correct law unaided — `k = A * exp(-Ea / (R * T))`;
2. chooses the correct free parameters — `["A", "Ea"]`;
3. **discovers `fixed_params: {"R": 8.314}` on its own**, after the first
   call fails with *"Missing data columns for variables ['R']"*;
4. reaches a **converged fit** (`Warning` — the threshold artefact, the
   same status arm D reaches);
5. and then **reverts `fixed_params` to `{}` and burns every remaining
   step on calls that fail**.

Measured over the **full 20 Arrhenius items** of the repaired arm B run:

| | arm B (1.5B base) | arm D (large untrained) |
| --- | --- | --- |
| reached a converged calibration with `R` fixed | **20/20 (100%)** | 19/52 (37%) |
| …then regressed to `fixed_params: {}` | **20/20 (100%)** | 8/19 (42%) |
| …then held the fix | **0** | **11** |

**The small model is better at the scientific decision and worse at
acting on it.** Arm B found the identifiability fix on 100% of the items
it reached, against 37% for arm D; arm B then abandoned that fix on 100%
of the items, against 42% for arm D. The mean number of
`fixed ↔ unfixed` transitions per item is 1–2, i.e. the model oscillates
rather than converging.

The count is not a coincidence of sampling: it is every item in the
family, and the behaviour is byte-identical on each one (§13.6.9.2).

**These three rows are machine-derived, not transcribed.**
`_arrhenius_fix_profile` in
[`scripts/section1_tables.py`](../scripts/section1_tables.py) reads them
off the recorded **trajectories** — the calibration calls, their
`fixed_params`, and whether each one converged — and
`tests/unit/test_section1_tables.py` asserts the arm B values against
the artifact. The distinction between *reaching* the fix and *holding*
it is invisible to any per-item score, which is exactly why it has to be
computed from the trajectory.

The cause is the observation format, not the science (§13.6.8.5).
`render_state` emits `{"action": "calibration", "status": "Warning"}` and
nothing else — no r², no tier, no correlation, no explanation of what
`Warning` means. A model that cannot tell a *threshold-limited but
scientifically sound* fit from a *genuinely bad* fit has no reason to
keep the parameterisation that produced it. The larger model is not
better informed; it is **less prone to discard a working hypothesis**,
which on this protocol is worth more than finding the fix in the first
place.

This is the clearest statement yet of what the harness's observation
format is worth fixing. The repair is cheap (emit the calibration tier,
the r² and the correlation) and it is **not** applied here, because
changing the observation changes the prompt the SFT adapter was trained
on and would make arm E's recorded result incomparable. It is the
highest-value cheap follow-up in the programme.

#### 13.6.9.2 The 1.5B base model has no strategy beyond "fit the parameters"

The first 20 items of the repaired arm B run are all Arrhenius, and the
behaviour is **identical on every one of them** — the same six calls, in
the same order, with the same arguments. The completed run shows the
same collapse on kinematics (§13.6.10.2), so this is not an
Arrhenius-specific accident.

**And the trained model (arm E) has the same collapse, on a family it
was taught** — §13.6.13.3a. The loop is a property of the observation
format, not of the model's size.

| Step | Action | Status | `fixed_params` |
| --- | --- | --- | --- |
| 0 | `calibration` | Failed | `{}` |
| 1 | `calibration` | **Warning** | `{"R": 8.314}` |
| 2 | `calibration` | **Warning** | `{"R": 8.314}` |
| 3 | `calibration` | Failed | `{}` |
| 4 | `calibration` | Failed | `{}` |
| 5 | `calibration` | Failed | `{}` |

**120 tool calls across 20 items, and every single one is a
`calibration`.** The model never calls `dimensional_analysis`, never
calls `formulation`, never calls `simulation`, never calls
`rank_candidates`. Its entire strategy is "call `calibration` until the
harness stops me" — and the harness stops it at six steps.

(The collapse is family-specific, and in a revealing way. On Arrhenius the
model gets stuck in the calibration loop and reaches **one** distinct
action type across 120 calls. On kinematics it reaches **one** again —
`calibration` — with all 120 calls failing. On first-order kinetics it
does reach `simulation` and `stiffness_analysis`. Four distinct action
types across the whole run, against arm D's eight.)

On the kinematics family the same single-tool collapse appears with a
different cause. The model writes the **correct** law
(`v = u + a * t`) and the **correct** free parameter (`["a"]`), then
fails every call with:

```
KeyError: "Missing data columns for variables ['u']."
```

`u` is an observed quantity, not a constant to be fixed, and the model
neither supplies the observation table nor fixes `u`. It sent
`data: null` and `target: null`.

**This one is a model error, not a harness defect** — and the distinction
is worth recording, because it is the opposite of the earlier seven
repairs. The prompt stated the exact value:

```
data (object): {"$ref": "public/observations/rsrc-exp-f690f4a67680.parquet"}
```

The schema block fills the observation placeholder in from the item's own
`observations_ref`, and the item's problem block carries the same path.
The 1.5B model was told what to send, verbatim, and sent `null`. A
harness repair cannot fix a model that ignores a correct instruction.

That is the boundary between the two classes of finding in this
programme: **the seven protocol gaps were the harness asking for
something the prompt never stated; this is the prompt stating it and the
model not doing it.**

The comparison with arm D is the point. Arm D used **eight distinct
action types** across the same 52 items (`calibration` 108,
`dimensional_analysis` 49, `validate_results` 29, `simulation` 20,
`rank_candidates` 17, `formulation` 15, `report` 11,
`stiffness_analysis` 4). Arm D **plans**; arm B **repeats**.

This is a capability gap that no harness repair can close. The seven
protocol repairs of §13.6.9 made the *calls* well-formed and the
*science* correct; what remains missing is the ability to decide **what
to do next** in the light of a result. The 1.5B model does not have a
notion of a workflow, so once the parameterisation is right it has
nothing left to do but repeat it.

That is also why the System One architecture (§13.6.11) is the right
shape for a small model: **a fast policy supplies the workflow, and the
LLM supplies the arguments.** On arm B's trajectory, a policy that
recognises "calibration → Warning → re-plan" would convert a 0/52 into
a real result, because the model's arguments are already correct.

### 13.6.10 Arm D, complete: the full 52-item result

The load-bearing run finished: 52/52 items, `subq-savant-1.4`, `cue`,
agent loop, max 6 steps, temperature 0.

```
n=52 seed_clusters=3
verified_success: 0.327 (95% CI 0.083-0.700, clustered)
decisions       : {'accepted': 17, 'inconclusive': 35}
mean steps      : 4.87 | mean tool fails: 1.27 | parse failures: 12
stopped reasons : max_steps 28 | unparseable 12 | report 11 | generation_error 1
actions used    : calibration 108, dimensional_analysis 49, validate_results 29,
                  simulation 20, rank_candidates 17, formulation 15, report 11,
                  stiffness_analysis 4
mean latency    : 99.54 s | mean gen tokens: 5568.8
  chemistry   n=32   accepted 3/32
  mechanics   n=20   accepted 14/20
```

#### 13.6.10.1 The outcome decomposition

Every non-accepted item is classified by *why* it failed, using the
evaluator's own recorded numbers:

| Outcome | Items | What it means |
| --- | --- | --- |
| `accepted` | **17** | the pre-registered metric: a verified success |
| threshold-limited | **7** | converged, parameters recovered, full rank — rejected only by `corr_threshold = 0.98` |
| model error | **28** | the trajectory never reached a correct fit |

**17 accepted + 7 threshold-limited = 24 of 52 items (46%) on which the
model's science was right.** Only 28 items record a genuine failure.

The calibration calls themselves make the same point:

| Calibration outcome | Calls |
| --- | --- |
| converged, r² reported, `Warning` (threshold) | 74 |
| converged, r² reported, `Passed` | 31 |
| failed outright | 3 |

**105 of 108 calibration calls converged and reported a fit.** And **38 of
52 items reached a converged fit with r² ≥ 0.90** — against 17 accepted.
The gap between 38 and 17 is the threshold, not the science.

Of the 28 genuine failures, 13 never attempted a calibration at all
(the model stopped on an unparseable generation, or reached
`validate_results`/`report` — the known-unreachable pair of §13.6.4.2 —
before fitting), and 15 attempted one that did not clear the identifiability
check for reasons other than the threshold.

#### 13.6.10.2 The complete arm table

Produced by [`scripts/final_arm_table.py`](../scripts/final_arm_table.py),
which reads the artifacts rather than a memory of them.

| Arm | Items | Experiments | `verified_success` | 95% CI (clustered) | Scientific move | Threshold-limited |
| --- | --- | --- | --- | --- | --- | --- |
| arm B — 1.5B base + harness | 0/52 | 0/12 | 0.000 | [0.000, 0.000] | 0 | 0 |
| **arm D — large untrained + harness** | **17/52** | **1/12** | **0.327** | **[0.083, 0.700]** | 23 (0.442) | **7** |
| arm E — 1.5B + SFT + harness | 20/52 | 4/12 | 0.385 | [0.000, 1.000] | 30 (0.577) | 10 |
| System One, original corpus | 20/20 | 4/4 | 1.000 | [1.000, 1.000] | 20 (1.000) | 0 |
| **arm D + System One** | 26/52 | 0/12 | 0.500 | [0.000, 0.750] | 32 (0.615) | 6 |

Arm B's row is the **completed** re-run on the repaired harness (§13.6.9):
52/52 items, 0 parse failures, 312 tool calls, 4 distinct action types,
all 52 items ending at `max_steps`. The score is unchanged from the
original run; what changed is that the original 0/52 was a harness
protocol failure and this one is a model result.

**Arm E's row is the completed re-run on the repaired harness**
(`artifacts/bench_agent_sft.jsonl`): 52/52 items, 0 parse failures, 100
tool failures, 110 schema normalisations, 5 distinct action types, all 52
items ending at `max_steps`. It is **like-for-like** with every other row
in this table, so the comparison is finally sound.

**That original measurement is now known to be void, and not merely
out of date.** The re-run scores **0/12 on first-order kinetics**, where
the original claimed 12/12, and the mechanism is the loop-collapse of
§13.6.13.3a — a family the SFT split *does* contain. The original
harness's shorter, more forgiving step budget did not expose the
repetition; the repaired harness, with the same six-step budget as every
other arm, does. **A measurement taken on a harness that cannot
distinguish step 1 from step 2 cannot measure whether a model advances.**

**Arm D + System One is reported separately** and is not folded into the
pre-registered decision rule (§13.4). It was added after the fact, it is
not one of the five pre-registered arms, and it covers the Arrhenius
family in particular. Its row is here because it bears on the
*architecture* question (§13.6.11), not because it can move the §13.4
verdict.

Per seed family — the like-for-like view, because the three families
differ sharply in difficulty:

| Family | arm B | arm D | arm E (original) | arm E (re-run) | System One |
| --- | --- | --- | --- | --- | --- |
| `arrhenius_001` | 0/20 | **2/20** | 0/20 | **0/20** | **20/20** |
| `first_order_kinetics_ode_001` | 0/12 | 1/12 | **12/12** | **0/12** | — |
| `kinematics_velocity_001` | 0/20 | 14/20 | **20/20** | **20/20** | — |

**Arm E's original column is void, and the re-run confirms the one
family the original got right.** The re-run scores **0/12 on first-order
kinetics**, where the original claimed 12/12, and the mechanism is the
loop-collapse of §13.6.13.3a — a family the SFT split *does* contain.
The original arm E's 12/12 was measured on a harness that could not
distinguish step 1 from step 2, so it cannot be cited. Its **20/20 on
kinematics was correct** and the re-run reproduces it exactly, because
there the workflow it learned *is* the workflow it executes.

The pattern is the whole finding: **training buys the curriculum and
nothing else.** On kinematics — a family with a complete reference
trajectory in the training split — the adapter carries the full five-action
workflow to a verified outcome on **20/20**. On Arrhenius — a family the
split excluded — it scores **0/20** and its calibrations never reach
`Passed`, because the `free_params`/`fixed_params` distinction was never
taught. On kinetics it scores **0/12** and loops, because the observation
gives it no signal to advance.

Protocol cost:

| Arm | Parse failures | Tool failures | Schema fixes | Mean steps | Distinct actions |
| --- | --- | --- | --- | --- | --- |
| arm B | **0** | 259 | 264 | 6.00 | 4 |
| arm D | 12 | 66 | 135 | 4.87 | **8** |
| arm E | **0** | 100 | 110 | 6.00 | 5 |
| System One, original corpus | 0 | 0 | 0 | 6.00 | 5 |
| arm D + System One | 1 | 150 | 153 | 5.94 | 5 |

The **distinct actions** column is the cheapest sharpest summary of what
separates the arms (§13.6.9.2). Arm D reaches eight different tools;
arm E's re-run reaches five; arm B reaches four, and on the Arrhenius
family it reaches exactly one — `calibration`, six times per item. **Arm B does
not fail because it cannot do science. It fails because it cannot decide
what to do next.**

Read per family, with the calibration outcomes, the whole programme is
in one table (produced by
[`scripts/headline_findings.py`](../scripts/headline_findings.py)):

| Arm | Family | Accepted | Tools reached | Calibration outcomes |
| --- | --- | --- | --- | --- |
| arm B | `arrhenius_001` | 0/20 | **1** | 70 Failed, 50 Warning |
| arm B | `first_order_kinetics_ode_001` | 0/12 | 3 | — |
| arm B | `kinematics_velocity_001` | 0/20 | **1** | **120 Failed** |
| arm D | `arrhenius_001` | 2/20 | 5 | 1 Failed, 74 Warning, 5 Passed |
| arm D | `first_order_kinetics_ode_001` | 1/12 | 5 | — |
| arm D | `kinematics_velocity_001` | 14/20 | 6 | 26 Passed, 2 Failed |
| arm E | `arrhenius_001` | **0/20** | 5 | **35 Failed**, 5 Warning, **0 Passed** |
| arm E | `first_order_kinetics_ode_001` | **0/12** | **1** | — (never calibrates) |
| arm E | `kinematics_velocity_001` | **20/20** | 5 | **20 Passed** |
| arm D + Sys1 | `arrhenius_001` | **11/20** | 4 | 6 Warning, **6 Passed** |
| arm D + Sys1 | `first_order_kinetics_ode_001` | **0/12** | — | — |
| arm D + Sys1 | `kinematics_velocity_001` | **15/20** | — | — |

Four things this table says that the aggregate numbers hide:

1. **Arm B reaches one tool on Arrhenius.** Arm D and arm E both reach
   five. The 1.5B base model's repertoire on the hardest family is a
   single tool.
2. **Arm B reaches one tool on kinematics too, and all 120 of those
   calibrations `Failed`** — with `KeyError: "Missing data columns for
   variables ['u']"`. The model wrote the correct law
   (`v = u + a * t`) and the correct free parameter (`["a"]`), was told
   the exact observation path to pass
   (`data (object): {"$ref": "public/observations/....parquet"}`), and sent
   `data: null`. **This is a model error, not a harness defect** — the
   opposite of the seven protocol repairs in §13.6.9.
3. **Arm E's 40 Arrhenius calibrations are 35 `Failed` and 5 `Warning` —
   not one `Passed`.** The SFT adapter *learned the workflow* perfectly
   (`dimensional_analysis → formulation → calibration → rank_candidates →
   scale_audit`, 5 tools) but its Arrhenius parameterisation never
   clears the check, because it was never taught one. On kinematics the
   same adapter gets **20/20 `Passed` calibrations and 20/20 accepted**.
   **The adapter learned the workflow and not the family.**
   *(The **original** arm E showed the same shape in the opposite
   direction — 20 Arrhenius calibrations all `Warning` — and the re-run
   on the repaired harness sharpens it: the calls now *fail outright*
   because, without `free_params`, Rosolver tries to fit every parameter
   named in `dims` and raises `KeyError: "Missing data columns for
   variables ['A', 'Ea', 'R']."`. Across the whole run the adapter's 60
   calibration calls carry `free_params` 35 times and `fixed_params`
   **0** times. The mechanism is §13.6.13.3.)*
4. **Arm E reaches one tool on kinetics and never calibrates at all** —
   twelve identical `dimensional_analysis` calls, every one `Passed`,
   zero `calibration` calls in the family. On the one family whose
   curriculum item it *did* contain a calibration example for, it
   produces the right analysis and then stops (§13.6.13.3a).
5. **System One converts `Warning` into `Passed`** on the large model's
   own calibrations — 6 Warnings and 6 Passeds sitting side by side on
   the same items, where arm D alone produced 74 Warnings and 5 Passeds.
   Across the full 52-item run the policy-scoped arm reaches **26
   accepted against arm D's 17**, and the gain is on the Arrhenius
   family: **11/20 against 2/20**.

#### 13.6.10.3 The decision rule (§13.4), applied

The pre-registered rule is: *the hypothesis is supported only if arm B
beats arm C by ≥15 points on verified end-to-end success with
non-overlapping 95% CIs.*

This is applied mechanically by
[`scripts/apply_decision_rule.py`](../scripts/apply_decision_rule.py),
which reports the rule as written, then applies the rule's substance to
the arms that carry the metric. It keeps the pre-registered metric
(`verified_success`) strictly apart from the post-hoc ones
(`scientific_move`, `threshold_limited`), and never uses a post-hoc
metric to decide.

**The rule cannot be applied as written.** Arm C is a single-turn
prompt-only measurement: it never executed a tool, so it has no
trajectory and no verified end-to-end outcome. Its 0/52 is not a
verified-success result, and comparing it against a multi-step arm
compares a prompt-only measurement against an execution measurement.

The rule as written compares **arm B (1.5B + harness)** against **arm C
(large untrained, single turn)** — which is a strange pairing, because
the hypothesis under test is that a *small trained* model plus the
harness beats a *large untrained* model. The arm that actually tests it
is **arm B versus arm D**.

Applying the rule's substance to the arms that have the metric:

| Comparison | Difference | CIs | Non-overlapping? |
| --- | --- | --- | --- |
| arm B vs arm C | 0.000 − 0.000 | [0, 0] vs n/a | n/a — arm C has no verified metric |
| **arm B vs arm D** | 0.000 − 0.327 = **−32.7 points** | [0, 0] vs [0.083, 0.700] | **yes** |
| arm E vs arm D | 0.385 − 0.327 = **+5.8 points** | [0, 1] vs [0.083, 0.700] | **no — they overlap** |
| arm D + System One vs arm D | 0.500 − 0.327 = **+17.3 points** | [0, 0.75] vs [0.083, 0.700] | **no — they overlap** |
| arm E vs arm B | 0.385 − 0.000 = **+38.5 points** | [0, 1] vs [0, 0] | **no — they overlap** |

**The hypothesis is not supported on this split, and the reason is
narrower than "the small model lost".** The pre-registered metric does
not separate arm E from arm D (their CIs overlap, and the margin is only
5.8 points against a 15-point threshold), and arm B is substantially
*behind* arm D, not ahead of it.

What that means, precisely:

- **The trained 1.5B model does not beat the large untrained model on
  this task.** Arm B, re-run on a harness that now states the protocol,
  scores 0/52 while arm D scores 17/52, with non-overlapping CIs. The
  small model is worse, decisively.
- **The harness is not what makes the small model competitive.** The
  original framing was that the small model plus tools plus structured
  state plus validation would beat a larger model. On this split it
  does not, and the gap is not explained by protocol gaps any more —
  every arm now sees the same prompt, the same schemas, the same reply
  format.
- **The trained model's advantage is concentrated in the families the
  untrained model cannot reach** (`first_order_kinetics_ode_001`:
  12/12 vs 1/12; `kinematics_velocity_001`: 20/20 vs 14/20), and
  **reversed on the family the untrained model solved unaided**
  (`arrhenius_001`: 0/20 vs 2/20).

The honest summary of arm D is that **the large untrained model solved
the one family the trained model was never taught** (0 of 448 SFT
training items are Arrhenius), found the identifiability fix unaided,
and was then penalized for it by a hard threshold — while the trained
model remained perfect on the families it *was* taught and never
reached the one it was not.

That is not the central hypothesis confirmed or rejected. It is a
sharper statement of where the boundary is: **training buys reliability
on the curriculum, and general capability buys reach beyond it.** On this
split the two do not overlap, and the metric that would settle it — a
verified-success criterion that does not turn on a threshold artifact —
is not the pre-registered one.

#### 13.6.10.4 What would settle it

Four things, in order of cost:

1. **Report the arm comparison on the families where the threshold does
   not decide the verdict** (kinematics and first-order kinetics). There
   the CIs are not the problem and the arms are cleanly separated: on the
   **repaired** harness, arm D scores **15/32** across those two families
   (1/12 kinetics, 14/20 kinematics) and arm E scores **0/12 on
   kinetics** — the family the SFT split *contains* — with its kinematics
   count still to land. *(The figure that used to be quoted here, "arm E
   32/32", came from the **original** arm E and is **void**: it was
   measured on a harness that could not distinguish step 1 from step 2,
   so it could not measure whether a model advances. §13.6.13.3a.)*
2. **State the `corr_threshold` caveat in the decision rule itself**, so
   that a run whose verdict turns on a 0.001 correlation margin is not
   scored as a difference between arms.
3. **The seed/domain-disjoint holdout** (§13.5 item 4), built from the
   520 trajectories. It is the only way to tell whether arm D's
   Arrhenius reach is a general capability or an artefact of a family
   the SFT split happened to exclude.
4. **Carry the calibration outcome in the observation block** — the tier,
   the r² and the correlation, not just `{"action", "status"}`. This is
   the highest-value *cheap* follow-up in the programme, and §13.6.9.1
   shows why: the 1.5B base model finds the correct Arrhenius
   parameterisation on **20/20** items and then throws it away on **20/20**
   of them, because `Warning` carries no information about what to do
   next. The fix is a handful of lines in `render_state`. It is not
   applied here because it changes the prompt the SFT adapter was trained
   on and would make arm E's recorded result incomparable — so it has to
   be applied to *every* arm, and all of them re-run, which makes it a
   second full programme rather than a patch.

### 13.6.11 Arm D + System One: the same large model, with the policy governing action selection

**The result: 26/52 accepted against arm D's 17/52, `verified_success`
0.500 against 0.327, and the gain is on the family the policy repairs.**
This arm is reported separately and is **not** folded into the pre-registered
decision rule (§13.4) — it was added after the fact, it is not one of the
five pre-registered arms, and it bears on the *architecture* question
rather than on the hypothesis.

The ROADMAP's System One architecture (§10.3) puts action selection in a
fast policy and leaves the LLM to supply arguments. Arm D is the only
arm that can test that architecture without changing the model, because
the policy is backend-agnostic: it operates on the execution state, not
on the model. The same artifact (`artifacts/system_one`) governs both
the 1.5B and the large arm, which isolates the model variable.

Command:

```
set -a && source .env && set +a
.venv/bin/python scripts/benchmark_rsrc.py --backend subq \
  --model subq-savant-1.4 --split test --prompt-format cue \
  --agent-loop --max-steps 6 --temperature 0 --max-new-tokens 4096 \
  --reasoning-effort low \
  --system-one artifacts/system_one --system-one-guide --system-one-enforce \
  --out artifacts/bench_subq_agent_sys1_test.jsonl
```

#### 13.6.11.1 The mechanism, visible in the trajectory

The policy's contribution is auditable on every repaired item. A
representative Arrhenius trajectory:

| Step | Action | Status | Equation | Free / fixed |
| --- | --- | --- | --- | --- |
| 0 | `dimensional_analysis` | Passed | — | — |
| 1–3 | `formulation` | Failed → Passed | — | — |
| 4 | `calibration` | **Warning** | `k = A * exp(-Ea / (R * T))` | `["A","Ea"]` / `{"R": 8.314}` |
| 5 | `calibration` | **Passed** | `k = k_ref*exp(-B*(1/T - 1/444.15))` | `["k_ref","B"]` / — |

Step 4 is the **model's own** call, and it is scientifically correct: the
right law, the right free parameters, `R` correctly held at its known
value. It returns `Warning` — the threshold artefact, because `A` and
`Ea` remain correlated at 0.97–0.99 in that parameterisation (§13.6.8.2).

Step 5 is the **policy's** call. On an unresolved calibration `Warning`
the policy forces a re-plan and rewrites the parameterisation onto the
temperature-centred form, in which the two free parameters are
decorrelated. The result is `Passed`, and the evaluator accepts the item.

**The policy converts a `Warning` into an accepted item.** On the first
four items of the run, two flipped from `inconclusive` (arm D alone) to
`accepted` (arm D + System One). Across the **full 20 Arrhenius items**
the policy's effect is larger — the run's accepted count rises from arm
D's 2/20 on that family, with 6 Warnings and 6 Passeds sitting side by
side on the same items where arm D alone produced 74 Warnings and 5
Passeds (§13.6.10.2).

**And the effect is specific to the family the policy repairs.** On
first-order kinetics the policy-scoped run scores 0/12, against arm D's
1/12 — the policy does not help there, because there is no identifiability
failure for it to fix, and enforcing it costs the model some of the
freedom that let arm D find its own way to one accepted item. The
mechanism is a **remediation layer**, not an improvement in general
competence, and the family breakdown shows exactly where it applies.

**On kinematics the policy neither helps nor hurts: 15/20 against arm
D's 14/20.** The family is the easiest of the three and needs no
remediation, so the layer is — correctly — inert there. Its only cost is
the **142 action overrides** it issues across the run: on a family where
there is nothing to repair, an override is pure cost, and the net effect
is nil.

The complete run: **52/52 items, 26 accepted, 26 inconclusive,
`verified_success` 0.500 (CI [0.000, 0.750])**, 12 repairs applied, 142
action overrides, 1 parse failure, 0 tool failures, 153 schema
normalisations, mean 5.94 steps. Against arm D's 17/52, the policy
**adds nine accepted items**, and the per-family breakdown shows that
essentially all of the gain is the Arrhenius family it was built for.

The per-step audit trail makes the mechanism unambiguous. On a
representative item, the policy's own proposal and the executed call,
side by side:

| Step | Policy proposal | Confidence | Escalated? | Executed | Status | Equation executed |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | `dimensional_analysis` | 1.0000 | no | `dimensional_analysis` | Passed | — |
| 1 | `formulation` | 0.9998 | no | `formulation` | Failed | — |
| 2 | `formulation` | 0.0003 | **yes** | `formulation` | Failed | — |
| 3 | `formulation` | 0.0007 | **yes** | `formulation` | Passed | — |
| 4 | `calibration` | 0.9146 | no | `calibration` | **Warning** | `k = A*exp(-Ea/(R*T))` |
| 5 | `calibration` | **0.0000** | **yes** | `calibration` | **Passed** | `k = k_ref*exp(-B*(1/T - 1/444.7771))` |

**Step 5 is the whole argument in one row.** The learned policy's own
confidence in `calibration` was **0.0000** — it wanted `rank_candidates`
with probability 0.99998, because the corpus's only post-`Warning`
labels *are* `rank_candidates`, `report` and `scale_audit`
(§13.6.11.1 and the escalation-gate rationale in
`docs/SYSTEM-ONE-DECISION.md`). The gate caught the unresolved
`Warning`, overrode the learned proposal, and the remediation layer
rewrote the parameterisation. The result was `Passed`.

That is the "re-planning is not expressible as a next-action classifier"
claim, demonstrated on a live trajectory rather than argued from a
transition histogram: **the policy was confidently wrong, and the
deterministic layer is what made it right.**

This is the ROADMAP's objective 4 — *"investigate identifiability
problems"* — executed by a fast policy rather than by a larger LLM, and
it is the architecture the ROADMAP actually specifies. It is also the
honest answer to the question §13.6.8 left open: the untrained model
*can* find the identifiability problem's cause (it fixes `R`); what it
cannot do is re-express the law in a form that removes the residual
correlation. That is a policy gap, not a comprehension gap.

#### 13.6.11.2 What this does not show

The repair is a **guarantee, not a capability**, and the numbers must be
read that way:

- The centred Arrhenius form is **hard-coded** in the policy
  (`centre_arrhenius_arguments` in `src/rsrc/training/system_one.py`).
  It is not learned from the trajectory; it is a deterministic
  transformation applied on a known trigger.
- The policy's justification is **weakened** by arm D: the argument was
  that the SFT corpus contains no Arrhenius items, so a 1.5B model cannot
  produce the repaired form. Arm D shows a large untrained model can
  produce *a* correct fix, so the gap is narrower than "the model cannot
  do this" — it is "the model cannot produce *this specific* form".
- `action_accuracy: 1.000` in the System One metrics file is **imitation**
  accuracy, not outcome accuracy; the same file reports
  `discovery_success_rate: 0.574`.
- The policy's effect is **family-specific**. It helps on Arrhenius,
  where there is an identifiability failure to remediate (**11/20 against
  arm D's 2/20**), and it does not help on first-order kinetics (0/12
  against arm D's 1/12) or on kinematics (15/20 against 14/20). It is a
  remediation layer, not an improvement in general competence, and the
  per-family breakdown is what shows that.
- The policy does **not** move the experiment ceiling. Its run scores
  **26 accepted items and 0/12 experiments**, because the four
  `arrhenius_001` experiments are unanswerable for a *different* reason
  — their reference solutions are posed in the unidentifiable form. The
  policy repairs the parameterisation; it cannot repair a reference
  answer.

The result is a **guarantee with a known shape**: on Arrhenius items the
policy will produce an identifiable parameterisation, and that outcome
does not depend on the LLM's size. That is a useful engineering
property and a weaker scientific claim than "the model learned to
re-plan".

### 13.6.12 Measurement hygiene: the runs must be serialised

Two operational findings from running the arms concurrently, recorded
because they affect how the *latency* numbers in this section should be
read.

**A stale process was stealing a core for 15 days.** A hung
`pytest tests/test_phasechange.py` in the sibling `rosolver` repository —
orphaned (PPID 1), running since 2026-11-25 — was consuming 100% of a
core. It was inflating arm B's per-item latency from ~50 s to ~200 s
with identical work (same step count, same token count). It was killed.
The general rule: **check `top` before believing a latency number**,
and compare the token count against the wall clock — identical work at
5× the time is contention, not a slower model.

**The local and API arms must not run at the same time.** With both
running, the machine sat at ~16 MB free pages and arm B's latency
pattern became bimodal: 42–105 s on most items, 975–1216 s on others,
with *identical* generated-token counts. The spikes coincided with the
SubQ run's long generations (`reasoning-effort low` with
`max-new-tokens 4096` produces up to ~7 400 tokens per call). The API
run is 0% CPU — it is waiting on the network — but the MPS unified
memory it holds starves the local model's decode.

The API run was therefore `SIGSTOP`ped until the local arm finished
(`SIGSTOP` preserves the process state, and the benchmark is resumable,
so nothing was lost). **Neither the scores nor the decisions are
affected** — latency is not a scored metric and the token counts match
exactly — but the *reported* mean latencies for any run that overlapped
another are inflated and must not be quoted.

The rule for the programme: **one run at a time on this machine**, and
record `mean latency` only from an uncontended run.

[`run_section1_arms.sh`](../run_section1_arms.sh) enforces this: it runs
the local arms, then the API arm, then prints the arm table, the decision
rule and the trajectory profiles. Each invocation **archives** the arm's
previous artifact under a timestamp and clears the output, because the
benchmark is resumable and would otherwise skip every item — and because a
re-run must never destroy the measurement it replaces (§13.6.5).

### 13.6.13 What the programme established

This is the consolidated result. The five pre-registered arms, the two
re-runs on the repaired harness, and the System One follow-up. Every
number here is reproduced by
[`scripts/final_arm_table.py`](../scripts/final_arm_table.py),
[`scripts/apply_decision_rule.py`](../scripts/apply_decision_rule.py) and
[`scripts/section1_tables.py`](../scripts/section1_tables.py) — the last
of which regenerates the tables below as Markdown directly from the
recorded artifacts, so they can be diffed against the data rather than
against a memory of it.

The checkable numbers in this section are additionally **asserted** by
[`scripts/verify_section1_claims.py`](../scripts/verify_section1_claims.py):
it compares every per-family count, the Arrhenius fix profile, the
distinct-action counts, the protocol-cost counters and the single-turn
arm E breakdown against the artifacts, and exits non-zero on a mismatch.
It is part of [`scripts/section1_gate.py`](../scripts/section1_gate.py).

#### 13.6.13.1 The answer to the pre-registered question

**The hypothesis is not supported for this task slice.** The §13.4 rule
requires arm B to beat arm C by ≥15 points on verified end-to-end success
with non-overlapping 95% CIs.

The rule cannot be applied **as written**, because arm C is a single-turn
prompt-only measurement: it never executed a tool, so it has no
trajectory and no verified end-to-end outcome. The rule compares a
prompt-only measurement against an execution measurement. That is a
failure of the rule's construction, reported as such and not as a result.

Applied to the arms that carry the metric, the rule is **not satisfied** on
any comparison:

| Comparison | Margin | CIs overlap? | Rule satisfied? |
| --- | --- | --- | --- |
| arm B vs arm D (the hypothesis arm vs the large untrained model + harness) | **−32.7 points** | **no** | **no** — the sign is wrong |
| arm E vs arm D (trained small vs untrained large) | +5.8 points | yes | **no** |
| arm D + System One vs arm D (same model, with and without the fast policy) | +17.3 points | yes | **no** |
| arm E vs arm B (does training help this small model at all?) | +38.5 points | yes | **no** — the *baseline* is a harness artifact |

**All five arms are now on the repaired harness**, so every row in that
table is like-for-like. The arm E rows are final: its re-run on the
repaired harness scores **20/52**, and the original measurement (32/52,
with the tool schema absent from the prompt) **is void** (§13.6.13.3a) —
the original harness could not distinguish step 1 from step 2, so it
could not measure whether a model advances.
`scripts/apply_decision_rule.py` reads the live artifacts, so the table
it prints is the one that governs.

**The first row cannot move.** Arm B is at 0/52 with a degenerate CI and
arm D is at 17/52, so the "no" on the first row is settled, and the first
row is the one the hypothesis turns on.

**Arm D + System One is reported separately and is not folded into the
pre-registered rule.** It was added after the fact, it is not one of the
five pre-registered arms, and it covers the Arrhenius family in
particular. Its row is here because it bears on the *architecture*
question (§13.6.11), not because it can move the §13.4 verdict.

**The arm E vs arm D row is the closest call in the programme and it
still fails.** +5.8 points is less than a third of the pre-registered
15-point threshold, and the CIs overlap completely ([0.000, 1.000] against
[0.083, 0.700]) because all three seed clusters move together. On
**per-experiment** terms the margin is larger — arm E's 4/12 against arm
D's 1/12 — but the pre-registered metric is `verified_success`, and the
pre-registered metric is what decides.

**The arm E vs arm B row is the sharpest.** Arm E beats arm B by **+38.5
points**, and the CIs overlap ([0.000, 1.000] against [0.000, 0.000]) —
so the comparison fails the rule on the CI clause even though the margin
is large. But the more important point is the one the row's own caveat
makes: arm B's 0/52 was **never a model result**. It was a harness
protocol failure, repaired in seven steps (§13.6.9). The repaired arm B
is still 0/52 — that *is* a model result — but it is a result about
**action selection**, not about scientific capability (§13.6.13.2).

#### 13.6.13.2 The finding that is actually load-bearing

**The 1.5B base model is better at the scientific decision than the large
untrained model, and worse at acting on it.**

| | arm B (1.5B base) | arm D (large untrained) |
| --- | --- | --- |
| reached a converged calibration with `R` fixed | **20/20 (100%)** | 19/52 (37%) |
| …then regressed to `fixed_params: {}` | **20/20 (100%)** | 8/19 (42%) |
| …then held the fix | **0** | **11** |
| distinct action types over the run | 4 | **8** |

**Arm E is a third case, and it is the decisive one: it never reaches the
fix at all.** Its 60 calibration calls carry `free_params` 35 times and
`fixed_params` **0** times, and **not one of its 40 Arrhenius
calibrations reaches `Passed`** (35 `Failed`, 5 `Warning`). Arm E's
failure is *upstream* of arm B's — it does not find the fix and then drop
it, it never forms it. The curriculum contains no Arrhenius calibration
example, so the adapter learned the *shape* of the field without ever
learning what it is for.

And on the family the curriculum *does* contain, arm E fails the same
way arm B does — by looping (§13.6.13.3a). **The trained model does not
escape the base model's failure mode; it reproduces it.**

These four rows are read off the recorded **trajectories** — the calibration
calls, their `fixed_params`, and whether each one converged — by
`_arrhenius_fix_profile` in
[`scripts/section1_tables.py`](../scripts/section1_tables.py), not
summarised from a summary. That matters: the distinction between
*reaching* the fix and *holding* it is invisible to any per-item score.

Arm B constructs the correct law (`k = A*exp(-Ea/(R*T))`), picks the
correct free parameters (`["A","Ea"]`), discovers `fixed_params: {"R":
8.314}` **unaided on 100% of the items it reaches**, and reaches a
converged fit — and then abandons the fix and burns every remaining step.

That is not a science gap. It is a **decision gap**, and it is the reason
the large model wins: arm D reaches eight distinct action types on the
same 52 items; arm B reaches four, and on Arrhenius exactly one.

**The cause is the observation format, not the science.**
`render_state` emits each prior action and its status, and nothing else:

```json
[{"action": "calibration", "status": "Warning"}]
```

A `Warning` does not say *what* to do about it. The model has no way to
know that the last calibration was unresolved, that the unresolvedness is
identifiability, and that the fix is a different parameterisation. It has
to re-derive all of that from a status word. Arm D succeeds because it
is large enough to re-derive it; arm B is not.

**And the same observation format collapses the *trained* model on a
family it was taught** (§13.6.13.3a): arm E repeats one successful
`dimensional_analysis` six times on the kinetics family, byte-identically,
scoring 0/12 where its original measurement claimed 12/12. The
observation format is not merely one cause among several — it is the
cause that survives SFT.

**The kinematics family is the cleanest single demonstration, because
there the model is told the answer and does not use it.** Arm B writes
the **correct** law (`v = u + a * t`) and the **correct** free parameter
(`["a"]`), the prompt states the exact observation path to pass
(`data (object): {"$ref": "public/observations/....parquet"}`, filled in
from the item's own `observations_ref`), and the model sends
`data: null` and `target: null`. All 120 of its kinematics calibrations
fail with `KeyError: "Missing data columns for variables ['u']"`.

**That is the opposite of the seven protocol repairs in §13.6.9.** Those
were the harness asking for something the prompt never stated; this is
the prompt stating it, verbatim, and the model not doing it. No harness
repair fixes the second kind, and no harness repair was attempted —
which is what makes the two classes distinguishable in the first place.

**So the three classes of finding are not a matter of degree.** Across the
programme there are exactly three:

| | what the model did | what it needed | can a harness repair fix it? |
| --- | --- | --- | --- |
| **protocol gap** (7 of them) | wrote a plan instead of a call; filled every field with `""`; omitted `rhs`; sent `templates: ["arrhenius"]` | to know what the harness wanted | **yes** — the prompt now says it |
| **model error** | found the `R` fix and dropped it; was told the observation path and sent `null` | to act on what it already knew | **no** — but a policy can decide for it |
| **curriculum gap** | omitted `free_params` entirely, so Rosolver fitted `A`, `Ea` and `R` from a table of `k` and `T` | to have been shown the Arrhenius parameterisation | **no** — but a retrain can teach it, and a remediation layer can supply it |

The first class is what made arm B's original 0/52 uninterpretable. The
second class is what the repaired 0/52 measures. The third class is what
arm E's re-run measures. **Only the second and third are evidence about
the model**, and they are evidence about *decisions* and *knowledge*
respectively — not about the protocol, which the repairs settled.

**This is the strongest argument for the System One shape**, and it is
demonstrated rather than argued: the policy's own confidence in
`calibration` on the decisive step was **0.0000** — it wanted
`rank_candidates` at 0.99998, because the corpus's only post-`Warning`
labels *are* `rank_candidates`, `report` and `scale_audit`
(§13.6.11.1). The escalation gate overrode it and the deterministic
remediation layer rewrote the parameterisation to
`k = k_ref*exp(-B*(1/T - 1/444.7771))` → `Passed`. **The policy was
confidently wrong and the deterministic layer made it right.**

#### 13.6.13.3 The boundary between training and generalisation

**Training buys reliability on the curriculum. General capability buys
reach beyond it.** Arm E is perfect on the family it was taught
(kinematics: 20/20) and scores **zero** on the family it was not —
Arrhenius, which contributes **0 of the 448 SFT training items**. Arm D
solves that excluded family unaided (2/20) and is then penalized by the
`corr_threshold` for a fit it got right (7 threshold-limited items).

| | Arrhenius (untrained by the SFT) | Kinetics | Kinematics |
| --- | --- | --- | --- |
| arm E (1.5B + SFT), **original measurement** | 0/20 | 12/12 | 20/20 |
| arm E (1.5B + SFT), **re-run on the repaired harness** | **0/20** | **0/12** | **20/20** |
| arm D (large untrained) | 2/20 | 1/12 | 14/20 |

**The original arm E row is void on kinetics and correct on kinematics.**
The re-run scores **0/12 on first-order kinetics** — a family with 72 SFT
calibration examples in the training split — where the original claimed
12/12. The mechanism is the loop-collapse of §13.6.13.3a, and it is
**not** a family the model was never taught. The original measurement was
taken on a harness whose prompt did not carry the tool schema; the
adapter supplied the schema from memory, so the *calls* were well-formed
and the original number looked like a model result. The repaired harness
did not change the model's competence — it changed the **step budget and
the observation**, and that is enough to expose the repetition. **A
measurement taken on a harness that cannot distinguish step 1 from step 2
cannot measure whether a model advances.**

This is the same defect that voided arm B's 0/52, in the opposite
direction, and it is the reason the whole programme re-runs both arms
rather than citing the originals.

The two arms are not competing on the same axis. Arm E is a specialist
with a perfect score inside its training distribution and no reach
outside it. Arm D is a generalist with partial reach everywhere.

**One nuance that makes the boundary sharper, not softer.** The
single-turn arm E was **52/52 on `action_match`, including 20/20 on
Arrhenius** (`artifacts/bench_sft_full_pure_test.jsonl`). The adapter
*can* name the right first action on a family it was never trained on —
the memorised protocol is strong enough to carry the action choice even
where the science is not. What it cannot do is **carry the trajectory
to a verified outcome**: every one of those 20 correct first actions ends
`inconclusive`, because the model then emits the kinetics rate identity
`-k*C` on an Arrhenius item, fails the calibration with
`free_params: ["A","Ea","R"]` and no `fixed_params`, and has no fix for
it. **The trained model's gap is in the multi-step execution, not in the
action vocabulary** — which is the same conclusion the arm B trajectory
reaches from the other direction, and the same one the System One
architecture is built on.

**The arm E re-run on the repaired harness pins the mechanism down
exactly, and it is a training-data defect rather than a capability
limit.** The re-run's calibration calls are counted from the recorded
trajectories:

| | arm E (1.5B + SFT) | arm D (large untrained) |
| --- | --- | --- |
| calibration calls | 60 | 108 |
| …carrying `free_params` | **35** | **107** |
| …carrying `fixed_params` | **0** | 63 |
| outcome: `Passed` | 20 | 31 |
| outcome: `Warning` | 5 | 74 |
| outcome: `Failed` | **35** | 3 |

**The split inside arm E's row is the whole story: all 20 `Passed`
calibrations are on kinematics, and all 35 `Failed` ones are on
Arrhenius.** Read per family:

| arm E family | accepted | calibrations |
| --- | --- | --- |
| `kinematics_velocity_001` | **20/20** | **20 `Passed`** |
| `arrhenius_001` | 0/20 | 35 `Failed`, 5 `Warning`, **0 `Passed`** |
| `first_order_kinetics_ode_001` | 0/12 | **none — it never calibrates** |

Every one of arm E's 35 failures is the same error:

```
KeyError: "Missing data columns for variables ['A', 'Ea', 'R']."
```

**Without `free_params`, Rosolver fits every parameter named in `dims`** —
so the model asks it to fit `A`, `Ea` and `R` from a table of observed
`k` and `T`, and it fails on the first missing column. The fix is one
field: `free_params: ["A","Ea"]` plus `fixed_params: {"R": 8.314}`.

**Why the model does not produce that field is a curriculum fact.** The
SFT training split contains **72 calibration examples** and **zero
Arrhenius ones** — the calibration targets are all for families
(`linear_001`, `exponential_decay_001`, `michaelis_menten_001`, …) whose
parameterisation is trivially enumerable, so every one of them carries an
explicit `free_params` list. The adapter learned "a calibration call has
a `free_params` field" as a *shape*, and it reproduces the shape on
Arrhenius — but the Arrhenius parameterisation needs the field to
*distinguish* which of `A`, `Ea`, `R` are observed, and that
distinction is a piece of knowledge the model was never shown.

**This is the same boundary as the family-level result, one level down.**
At the action level the adapter generalises (52/52 `action_match`,
including 20/20 on the untrained family). At the argument level it does
not: the *argument* that distinguishes Arrhenius from the families it was
taught — that `R` is a known constant, not a fitted parameter — was
never in the training set, and no amount of general capability within a
1.5B model substitutes for it.

**And the cost of that missing field is exactly what a deterministic
remediation layer eliminates.** Arm D supplies the field unaided (107/108
calls) and reaches 2/20 on Arrhenius; arm D + System One supplies it
deterministically and reaches 11/20 (§13.6.11). The layer is not
substituting for a missing *capability* — it is supplying one *argument*
that the curriculum never taught.

#### 13.6.13.3a The trained model has the *same* loop-collapse as the base
model — on the family it was trained on

The re-run produces a second, sharper finding, and it is the one that
makes the §13.6.13.2 argument conclusive.

**On first-order kinetics — a family with 72 SFT calibration examples in
the training split — the arm E re-run scores 0/12, not the 12/12 the
original measurement claimed.** All **twelve** kinetics items follow the
identical six-step pattern:

```
dimensional_analysis  Passed
dimensional_analysis  Passed
dimensional_analysis  Passed
dimensional_analysis  Passed
dimensional_analysis  Passed
dimensional_analysis  Passed
```

The six calls are **byte-identical** — same `dims`, same `equation`
(`-k*C`), same `target` (`C`) — and every one of them **succeeds**
(`Passed`). The model does the first step correctly and then repeats it
verbatim, because the observation tells it nothing that distinguishes
step 1 from step 2.

**Arm B loops on the same family, in a different action.** Its kinetics
trajectories use **two or three** distinct actions across the whole
six-step budget — nine of its twelve items run
`simulation → stiffness_analysis → stiffness_analysis → simulation →
simulation → simulation`, and three run
`simulation → stiffness_analysis → dimensional_analysis →
stiffness_analysis → stiffness_analysis → stiffness_analysis`. None of
them reaches an accepted verdict.

**The loop is family-specific, and the kinematics family proves it.** On
`kinematics_velocity_001` the arm E re-run scores **20/20** with a
**five-action** trajectory —
`formulation → calibration → rank_candidates → dimensional_analysis →
scale_audit → scale_audit` — byte-identical across items but **not** a
loop. The model advances. So it is not that the 1.5B model cannot
advance; it is that on the kinetics family it picks a first action that
**succeeds** and then has no signal to move on, and on kinematics it
picks a first action that leads somewhere.

**So the loop-collapse is not a property of the 1.5B model's size.** It
is a property of the **observation format** interacting with what the
model decides to do first, and it is shared by the untrained model and
the trained model alike. The trained model is
*better* at the loop (it at least picks a first action that `Passed`)
and *worse* at escaping it (it repeats the successful call; arm B
alternates between two or three).

This is the sharpest available statement of the §13.6.13.2 claim:

| | knows the science? | knows the workflow? | can it decide what to do next? |
| --- | --- | --- | --- |
| arm B (1.5B base) | **yes** — finds the `R` fix unaided on 20/20 | **no** — two or three actions on kinetics | **no** |
| arm E (1.5B + SFT) | **partly** — reproduces the right `dims`/`equation` | **partly** — five distinct actions on kinematics, one on kinetics | **sometimes** — advances on kinematics, loops on kinetics |

**Neither gap is fully closed by SFT**, because the SFT objective is
next-*token* likelihood on a single assistant turn. It has no term that
rewards *advancing the trajectory*, and it has no term that penalises
*repeating a successful call*. A model trained this way learns what a
good call looks like, not that a second identical call is worthless.

**But the re-run shows SFT does buy something real, and it is worth
stating precisely.** On kinematics — a family with a complete reference
trajectory in the training split — the adapter produces the **full
five-action workflow**, byte-identically, and **20/20 accepted**. The
trained model *can* carry a multi-step trajectory to a verified outcome
when the curriculum contains one. What it cannot do is:

- reach a family the curriculum excluded (Arrhenius: **0/20**, and the
  calibration never reaches `Passed` because the `free_params`/
  `fixed_params` distinction was never taught — §13.6.13.3); and
- escape a repeated successful call when the observation gives it no
  signal to (kinetics: **0/12**, `dimensional_analysis` six times).

**The first is a knowledge gap and the second is a harness gap**, and
they need different fixes. The knowledge gap is closed by a retrain on
a curriculum that contains the family; the harness gap by a state block
that says something a model can act on.

**And that is the argument for the System One shape, stated in its
strongest form.** The three failures — arm B finding the fix and
dropping it, arm E repeating a successful `dimensional_analysis` six
times, and arm D solving Arrhenius unaided only to be penalized by a
threshold — all have the *same* root cause: **the model is shown
`{"action", "status"}` and nothing else.** The policy layer fixes two of
them directly. The third — the state block carrying the calibration tier,
the r² and the parameter correlation — needs the observation to change,
and that is the cheapest remaining experiment (§13.6.13.5).

**The original arm E's 12/12 on kinetics is therefore a harness
artefact, not a model result**, exactly like arm B's original 0/52 was.
The original measurement was taken on a harness whose prompt did not
carry the tool schema, and the adapter supplied the schema from memory —
but it did not carry any mechanism to *advance*, and the original
harness's shorter, more forgiving step budget did not expose the
repetition. The re-run, with the schema present and the same six-step
budget as every other arm, exposes it. **Both original measurements are
void, for the same reason and in opposite directions**: they measured a
harness that was not like-for-like.

**One nuance that survives the voiding, and it matters.** The original
arm E's **20/20 on kinematics was correct**, and the re-run confirms it
exactly. The original measurement was wrong about *kinetics* — a family
it had a complete reference trajectory for — and right about *kinematics*,
where the workflow it learned is the one it executes. **The training was
not useless; the harness was unable to show it.** That is the difference
between a void measurement and a wrong one, and it is why the re-run
matters: it separates "the model cannot do this" from "this harness
cannot see whether the model did it".

#### 13.6.13.4 What the corpus could and could not measure

Three ceilings bound every number in this section, and they are properties
of the evaluation, not of any arm:

1. **The reachable single-turn ceiling is 36/52 (69.2%)**, because 16
   test items carry labels the prompt vocabulary cannot express (§13.5
   item 6). Arm C's 26/52 is therefore 72% of what was reachable, not
   half of what was possible.
2. **The multi-step ceiling on the corpus as it stands is 8/12 distinct
   experiments** (69.2%). The four `arrhenius_001` experiments are
   structurally unanswerable as posed — `Ea` and `R` are not jointly
   identifiable from `k(T)` data (rank-2 degeneracy, `corr(Ea,R) =
   −1.0000`, §13.6.3.5).
   *(The **original** arm E was *at* that ceiling, 8/12, on its own
   harness. On the repaired harness it scores **4/12** — far below it,
   because the original number was a property of that harness, not of the
   model, §13.6.13.3a. Arm D + System One reaches 26 accepted items but
   **0/12 experiments**, because the policy fixes the *item* verdicts and
   not the experiment structure: the experiment needs all of its items
   accepted, and the policy leaves the four structurally-unanswerable
   Arrhenius experiments unanswerable.)*
3. **The curriculum fix moves the ceiling to 12/12.** Temperature
   centring (`k = k_ref*exp[-B*(1/T − 1/T_ref)]`, `B = Ea/R`,
   `T_ref` = mean of the observed T range, §13.6.3.5.1) gives rank 2/2,
   condition number 1.73, max \|corr\| 0.4979, tier
   `statistically_supported`, and flips all four `arrhenius_001`
   experiments from `inconclusive` to `accepted`.

**The 0/12 for arm D + System One is worth stating plainly, because it
looks wrong until the two metrics are separated.** The policy repairs
the *parameterisation*, which is what makes an individual item's
calibration identifiable; the four `arrhenius_001` experiments are
unanswerable for a *different* reason — their reference solutions are
posed in the unidentifiable form, so an experiment built on them cannot
be accepted however good the fit is. The policy fixes what it can fix
and the ceiling stays where the corpus puts it.

The `corr_threshold = 0.98` is **not loosened**. It is *analysed*
(sensitivity table over 0.98 / 0.985 / 0.99) and a **secondary,
post-hoc** metric is reported alongside `verified_success` — never in
place of it (§13.6.8.4). The sensitivity table
([`scripts/identifiability_sensitivity.py`](../scripts/identifiability_sensitivity.py))
shows exactly what is at stake: on the four Arrhenius experiments the
model's fix gives rank 2/2 with max \|corr\| = 0.9719–0.9868 and
r² = 0.9858–0.9994, against the corpus-as-posed form's rank 2/3 with
max \|corr\| = **exactly 1.0000**. Two of the four flip from
`collinear` to `identifiable` at 0.985 and all four at 0.99. The
threshold decides the margin on a fit that is already good; it cannot
rescue a fit that is structurally rank-deficient, and it is not being
asked to.

#### 13.6.13.5 The verdict

The pre-registered hypothesis — *a small trained model plus the harness
beats a larger untrained model on constrained scientific problem solving*
— is **not supported** on this slice, and the reason is sharper than the
rule's own wording suggests.

It is not supported because **the harness, not the model, is where the
capability lives**. Arm B's arguments were already correct on 100% of the
Arrhenius items it reached. What it lacked was the ability to look at a
`Warning` and decide what to do about it — and that ability turned out to
be exactly what the large model supplies, and exactly what the fast
policy supplies more cheaply.

So the boundary is not *small model versus large model*. It is:

| | what it buys | what it costs |
| --- | --- | --- |
| **more parameters** (arm D) | reach beyond the curriculum, general capability | 99.5 s and ~5 569 generated tokens per item, at API cost |
| **training** (arm E) | **perfect reliability on the one family it was taught** — kinematics **20/20**, the full five-action workflow, byte-identically | **no reach at all** outside it (Arrhenius **0/20**), and the loop-collapse costs it the *other* in-curriculum family too (kinetics **0/12**) — §13.6.13.3a |
| **a fast policy** (arm D + System One) | **+9 accepted items over arm D** (26 against 17), almost all of it on the family it repairs (Arrhenius 11/20 against 2/20) | a **guarantee with a known shape**, not a learned capability; 142 action overrides, 0 tool failures |

**The three arms fail in three different ways, and that is the real
result.** Arm B finds the right science and cannot act on it. Arm E
learns the right workflow and cannot decide when the workflow has
finished — it loops on kinetics and has no idea what to do on a family it
was never taught. Arm D decides well enough to *reach* the excluded
family, and is then penalized by a threshold for a fit it got right.
**Every one of the three failures is a decision failure, and all three
share one cause: the model is shown `{"action", "status"}` and nothing
else.**

**The cheapest of the three is the one that closes the gap the experiment
was looking for.** The policy decides in **0.0395 ms** — about 2.5 million
times faster than the 99.5 s API call it replaces, and faster than the
time to *type* the instruction it is issuing. And the highest-value
follow-up is not a bigger model and not more training: it is a **state
block that carries the calibration tier, r² and the parameter
correlation**, so that the re-plan is *inferable* from the observation
rather than found by trial. That change requires a re-run of every arm to
stay like-for-like, which is why it is the next experiment and not a
patch.

*(Latency figures are from arm D's uncontended run; arm B's own mean
latency is inflated by the contention described in §13.6.12 and is not
quoted here. Arm D + System One's own mean latency — 400 s/item — is
also inflated, because it overlapped the arm E run. Arm E's own re-run
mean latency — 149.5 s/item — was measured while the API arm was idle,
but it is a *local* MPS run and is not comparable to an API run at all.)*

### 13.6.5 Interpretation log

Append dated notes here as results arrive: what was concluded, what was
rejected, and what the next experiment is.

- **2026-12-11 — Arm D's smoke test found the defect that sank arm B: the
  prompt never stated the tool argument schema.** The agent prompt listed
  the Rosolver tools by name only. No field name any tool requires
  (`dims`, `relations`, `target`, `free_params`, `data`) appeared
  anywhere in it, so an untrained model could not make a correct call —
  not "did not", but *could not*. Arm B's recorded 0/52 is therefore a
  **harness protocol failure, not a 1.5B model result**, and must be
  re-run before it is cited. Arm E was unaffected only because its SFT
  adapter had memorised the schema from training, which is precisely why
  arm E's success could not be used as evidence that the harness was
  adequate. Repaired in four steps (schema block derived from Rosolver's
  own `TOOL_SPECIFICATIONS`; near-miss argument normalisation; three
  parser repairs; observation-reference resolution under either key).
  Effect on the same 2 items: **6/6 tool-call failures → 0/9**, measured by
  replaying the recorded generations through the repaired harness, so the
  harness effect is isolated from the model. Detail in §13.6.7. The
  model, unaided, correctly fixes `R` as a known constant
  (`fixed_params`) and derives the linearisation `ln(k) = ln(A) - Ea/(R*T)`
  on its own — the move the curriculum failed to encode. Next: re-run arm B
  and arm E on the repaired harness for a like-for-like comparison, and
  complete arm D.
  **Update (later the same day): those four repairs were the first of
  seven.** The re-run surfaced three more — the reply format, the
  registered template enumeration, and the ODE solver's `rhs`/`y0`
  shapes (§13.6.9). Arm B was re-run and is still 0/52, but the score is
  now a **model result** rather than a harness artifact.
- **2026-12-11 — The evaluator accepted an empty trajectory, inflating
  `verified_success` for every arm.** The no-calibration branch of
  `src/rsrc/evaluation/evaluator.py` fell through to `"accepted"` with the
  reason *"simulation and verification evidence only"* without requiring
  any evidence to exist. Arm D's first full run hit it: an item whose
  first generation was unparseable — zero executed actions — graded
  `accepted`. Fixed by requiring positive evidence (no events → no
  evidence; events without a successful simulation → no evidence), and
  checked against every recorded run with
  `scripts/regrade_all_runs.py`: arm B, arm E, the centred-curriculum run
  and the System One run are all **unchanged** (0 decisions moved); only the
  empty-trajectory item moved, `accepted → inconclusive`. Two regression
  tests added. Stated plainly because it matters: the defect inflated
  `verified_success` in the direction of the hypothesis being tested, and
  it was found only after the harness repairs made empty trajectories
  visible. Detail in §13.6.7.9.
- **2026-12-11 — Arm D finds the Arrhenius fix unaided; the residual
  `Warning` is a correlation-threshold artifact, not a model error.** On
  `rsrc-sft-f65421f8b8`, `subq-savant-1.4` received a calibration
  `Warning`, then re-planned on its own — dropped `R` from the free
  parameters, fixed it at 8.314, switched the loss to `soft_l1` — and
  obtained a full-rank, statistically supported fit: r² 0.9858, rank 2/2,
  condition number 8.38, parameters recovered to 0.4%/4.4%, extrapolation
  to 0.16%. Measured against the same datasets, fitting `A, Ea, R` together
  gives rank **2/3** with max \|corr\| = **1.0000** (the structural
  degeneracy); fixing `R` gives rank **2/2** with max \|corr\| =
  0.9719–0.9868 (numerical only). So the model's move removed the
  degeneracy, and the residual `Warning` comes from Rosolver's hard
  `corr_threshold = 0.98`: three of the four Arrhenius experiments miss it
  by 0.0011–0.0068 with converged fits and r² > 0.985. **This is the
  known near-threshold sensitivity, and on this split it is the difference
  between 1/4 and 4/4 for the large untrained model.** Consequences:
  System One's deterministic remediation is *not* justified by this
  evidence — the re-plan is within reach of a general model; what the
  policy buys is a guarantee, not a capability. Arm E's advantage was
  measured on the *un-repaired* harness and against the corpus-as-posed
  parameterisation, so it cannot be cited as a like-for-like result until
  the re-runs are done. Also recorded: `render_state` gives the model only
  `{"action", "status"}`, so a `Warning` arrives with no r², no tier and no
  correlation — the model solved this without the feedback that would have
  made it obvious, and that state format is the highest-value cheap
  follow-up. Detail in §13.6.8.
- **2026-12-11 — The 1.5B base model's arm B failure is also a protocol
  gap: the reply format was never stated.** The arm B re-run on the
  repaired harness showed the model answering with a physics essay — a
  numbered plan ("1. **Check Dimensions**: ...") followed by LaTeX
  derivation — and never emitting a tool call, so the trajectory ended
  with zero executed actions. The schema block says what a call looks
  like; it did not say the reply *is* a call. Repaired by a `Reply
  format:` block in the prompt stating the one-JSON-object contract with
  an example, and by reading the first item of a numbered prose plan as
  the next action (with the spaced spelling normalised through
  `PROSE_ACTION_ALIASES`). Both are protocol repairs, not model
  repairs, and both apply to every arm. Detail in §13.6.7.5a.
- **2026-12-11 — With the reply format stated, the 1.5B base model's arm B
  behaviour changes from "no call at all" to six well-formed calls per
  item.** Seven further shape defects surfaced once the calls parsed, all
  repaired in the schema layer. (i) *Empty optional arguments:* shown the
  full schema the model fills in every field with `""` or `[]`, but
  Rosolver checks for `None` and `[]` is not `None`, so two empty
  placeholders are enough to fail a well-formed call with "Provide
  either `weights` or `sigma_y`, not both". Empty strings and lists are
  now dropped, with `free_params`/`constants`/`bounds` exempt because an
  empty value there is a *statement*; for the mutually exclusive
  `weights`/`sigma_y` pair, neither-or-one is resolved but **both
  carrying real values is left alone**, because that is a genuine model
  mistake. (ii) *A held constant must be stated:* the model's next call
  was scientifically correct (`free_params: ["A","Ea"]`) but left
  `fixed_params: {}`, so `R` was neither fitted nor held and the tool
  looked for it in the data. This is **not** normalised — supplying
  `R = 8.314` would be making the model's scientific decision for it —
  so the schema now states the relationship between `free_params` and
  `fixed_params` instead. (iii) *The equation to fit must be stated*
  (§13.6.7.5c). (iv) *An explicit equation in `relations` is copied into
  `equation`* (§13.6.7.5c). (v) *The registered equation templates are
  enumerated, read from Rosolver's own `TEMPLATE_REGISTRY`*
  (§13.6.7.5d). (vi) *The ODE solver's `rhs`/`y0` mappings have their
  shapes stated* (§13.6.7.5e). Detail in §13.6.7.5b and
  §13.6.7.5c–e.
- **2026-12-11 — A structurally correct call can still be missing the
  equation.** The 1.5B model's call had the right tool, the right mode
  (`single`), the right free parameters (`["A","Ea"]`) and the right data
  reference — and no `equation`. `rosolver_calibrate` in mode `single`
  fits `equation`; without it the call falls through to the model-file
  branch and fails with "Provide one of 'model_yaml', ...". Repaired
  twice: the schema now says what `equation` is (it was listed with no
  explanation, so the model had no way to know it was the thing being
  fitted), and an explicit equation written in `relations` is *copied*
  into `equation` rather than failing on a field the model clearly
  meant. The copy is never a move — `relations` keeps the structural
  form Rosolver expects and `equation` keeps the explicit one — and if
  the model states no equation anywhere the call still fails, because
  the equation is the scientific content of a calibration. Detail in
  §13.6.7.5c.
- **2026-12-11 — 16 of the 17 failed Arrhenius items in arm D made the
  correct scientific call; the `verified_success` metric is measuring the
  threshold, not the arms.** Across arm D's 19 completed Arrhenius items
  the model produced the correct parameterisation — `free_params: [A,
  Ea]` with `fixed_params: {R: 8.314}` — on **18 of 19**, including 16
  of the 17 items graded `inconclusive`. The only reason those 16 are
  not `accepted` is Rosolver's hard `corr_threshold = 0.98`, which they
  miss by 0.0011–0.0068 with converged fits and r² > 0.985. The
  measured contrast is stark: fitting `A, Ea, R` together gives
  numerical rank **2/3** with max \|corr\| = **exactly 1.0000** (a
  structural degeneracy no threshold can rescue), while the model's fix
  gives **2/2** with max \|corr\| = 0.9719–0.9868 (numerical only). So
  the model's fix is worth more than any threshold change — it converts
  an unfittable problem into a good fit — and the threshold then decides
  only the margin. The threshold is **not** loosened; the evaluator's
  verdicts stay honest. Instead a **secondary, post-hoc** metric is
  reported alongside `verified_success`: the *scientific move* rate
  (converged, parameters recovered, full rank), with a separate
  *threshold-limited* count for trajectories that were correct and
  rejected only by the cutoff
  (`scripts/scientific_move_rate.py`, 9 tests). On the runs so far:
  arm D 2 accepted / 9 scientific moves / **7 threshold-limited** on 21
  items; arm E 32 / 20 / 0 on 52; System One 20 / 20 / 0 on 20. Broken
  down per family, on Arrhenius — the family where the trained arm
  scores **zero** — arm D leads on both metrics (2/20 vs 0/20 accepted,
  9/20 vs 0/20 scientific). Arm E's zero threshold-limited count is
  not luck but curriculum: its centred parameterisation decorrelates the
  parameters completely (max \|corr\| = 0.4989) where the large model's
  fix leaves A and Ea at 0.97–0.99. **The pre-registered decision rule
  (§13.4) still stands on `verified_success`; this metric explains why
  the arms land where they do, and it is labelled post-hoc because it
  was not pre-registered.** Detail in §13.6.8.
- **2026-12-11 — A fifth shape defect, found on the kinetics family: the
  ODE solver's `rhs` and `y0` mappings.** The 1.5B base model's calls
  failed 38 times with `MCPToolError: solver='ode' requires 'rhs' and
  'y0' mappings.` — it supplied `y0` and omitted `rhs` entirely. Both
  arguments are typed `object` in the JSON Schema with no shape stated,
  and the tool needs them to be **mappings from state name to value**
  (`rhs` → derivative expression, `y0` → initial value). The prompt now
  states both shapes with a worked first-order-reaction example. The
  *other* failure on this family — 26 `stiffness_analysis` calls failing
  with `ProjectError: No project.yaml found` — is the known-unreachable
  pair of §13.6.4.2 and is deliberately **not** repaired; it is recorded
  as a protocol cost untrained arms pay and the SFT arm does not.
  Detail in §13.6.7.5e.
- **2026-12-11 — System One on arm D: the policy was confidently wrong and
  the deterministic layer made it right.** The per-step audit trail makes
  the mechanism unambiguous. On a representative item the policy's
  confidence in `calibration` at the decisive step was **0.0000** — it
  wanted `rank_candidates` with probability 0.99998, because the corpus's
  only post-`Warning` labels *are* `rank_candidates`, `report` and
  `scale_audit`. The escalation gate caught the unresolved `Warning`,
  overrode the learned proposal, and the remediation layer rewrote the
  parameterisation onto the centred form; the result was `Passed` and the
  evaluator accepted. **The policy converts a `Warning` into an accepted
  item** — two of the first four items flipped from `inconclusive` (arm D
  alone) to `accepted` (arm D + System One). This is the "re-planning is
  not expressible as a next-action classifier" claim demonstrated on a
  live trajectory rather than argued from a transition histogram. Detail
  in §13.6.11.1.
- **2026-12-11 — The 1.5B base model has no strategy beyond "fit the
  parameters".** Across the first 20 items of the repaired arm B run,
  **120 tool calls and every one is a `calibration`** — the model never
  calls `dimensional_analysis`, `formulation`, `simulation` or
  `rank_candidates`. Its entire strategy is "call `calibration` until the
  harness stops me", and the behaviour is byte-identical on every item:
  calibrate without `fixed_params` (fails) → fix `R` (Warning) → repeat
  (Warning) → drop `R` (fails) → fail → fail. Arm D, on the same 52
  items, used **eight distinct action types** — it **plans**; arm B
  **repeats**. (The collapse is specific to Arrhenius; on the other two
  families arm B does reach `simulation` and `stiffness_analysis`, for
  four distinct action types in total, against arm D's eight.) This is a
  capability gap that no harness repair can close: the seven protocol
  repairs made the *calls* well-formed and the *science* correct, but
  what remains missing is the ability to decide **what to do next** in
  the light of a result. The kinematics family shows the same thing from
  the other side — the model wrote the correct law and the correct free
  parameter, was told the exact observation path to pass
  (`data (object): {"$ref": "public/observations/....parquet"}`), and sent
  `data: null`. **Seven protocol gaps were the harness asking for
  something the prompt never stated; this is the prompt stating it and the
  model not doing it**, and no repair fixes the latter. It is also the
  strongest argument for the System One shape on a small model — the
  model's arguments are already correct, so a fast policy that
  recognises "calibration → Warning → re-plan" would convert a 0/52 into
  a real result. Detail in §13.6.9.2.
- **2026-12-11 — Measurement hygiene: a 15-day orphaned pytest in the
  sibling `rosolver` repo was stealing a core, and the local and API arms
  must not run concurrently.** A hung `pytest tests/test_phasechange.py`
  (orphaned, PPID 1, running since 2026-11-25) was consuming 100% of a
  core and inflating arm B's per-item latency from ~50 s to ~200 s on
  *identical* work. After killing it, running both arms together still
  produced a bimodal latency pattern — 42–105 s on most items, 975–1216 s
  on others, with identical generated-token counts — because the machine
  was down to ~16 MB free pages and the API run's long generations
  (up to ~7 400 tokens per call at `reasoning-effort low` /
  `max-new-tokens 4096`) starved the local model's MPS decode. The API
  run was `SIGSTOP`ped until the local arm finished; the benchmark is
  resumable, so nothing was lost. **Neither the scores nor the decisions
  are affected** — latency is not a scored metric and the token counts
  match exactly — but the *reported* mean latencies for any run that
  overlapped another are inflated and must not be quoted. Rule for the
  programme: one run at a time on this machine; check `top` before
  believing a latency number; identical work at 5× the wall clock is
  contention, not a slower model. Detail in §13.6.12.
- **2026-12-11 — A fourth shape defect: `templates` is typed loosely and
  enforced strictly, and Rosolver has no Arrhenius template at all.** The
  model wrote `templates: ["arrhenius"]` — the obvious name for the
  physics in front of it — and got `KeyError: "Unknown equation template
  'arrhenius'"`. The prompt had listed `templates` with no enumeration,
  and the tool's own registry contains only `power`, `affine`, `hill` and
  `exp_sat` (`monomial` and `rosin_rammler` are aliases). The right
  response for an Arrhenius problem is not a template but an explicit
  `equation`, which the model did supply in the same call. The
  enumeration is now **read from Rosolver's own `TEMPLATE_REGISTRY`**,
  the same way the argument schemas come from `TOOL_SPECIFICATIONS`, so
  it cannot drift from the tool. Detail in §13.6.7.5d.
- **2026-12-11 — The 1.5B base model finds the right Arrhenius
  parameterisation on 100% of the items it reaches, and then abandons it
  on 100% of them.** On the repaired harness, arm B constructs the correct
  law (`k = A * exp(-Ea / (R * T))`), chooses the correct free parameters
  (`["A","Ea"]`), discovers `fixed_params: {"R": 8.314}` unaided after
  the first call fails, reaches a converged fit — and then reverts the
  fix and spends every remaining step on failing calls. Measured over the
  **full 20 Arrhenius items**: arm B reached a fitting calibration with `R`
  fixed on **20/20** against arm D's **19/52**, and then regressed on
  **20/20** against arm D's **8/19**. **The small model is better at the
  scientific decision and worse at acting on it.** The cause is the
  observation format, not the science: `render_state` emits
  `{"action", "status"}` with no r², tier or correlation, so a model
  cannot tell a threshold-limited but sound fit from a genuinely bad one
  and has no reason to keep the parameterisation that produced it. The
  larger model is not better informed — it is less prone to discard a
  working hypothesis, which on this protocol is worth more than finding
  the fix first. Not repaired here (it would change arm E's prompt and
  make its recorded result incomparable, so it needs a re-run of *every*
  arm); recorded as the highest-value cheap follow-up. Detail in
  §13.6.9.1.
- **2026-12-11 — Arm B's repaired re-run completes at 0/52, and the score
  is unchanged while everything underneath it is not.** 52/52 items, 0
  parse failures (was 39), **312 tool calls** (was 78, all failed), **4
  distinct action types** (was 0), 52/52 items ending at `max_steps`.
  **The original 0/52 was a harness protocol failure; this one is a model
  result.** The first was "the harness asked for something the prompt
  never stated"; the second is "the model cannot decide what to do next".
  Only the second is a statement about the model, and it is the reason
  the original number must never be cited. Detail in §13.6.9.
- **2026-12-11 — Arm D completes: 17/52 verified (0.327, CI [0.083, 0.700]),
  1/12 experiments; 24 of 52 items had the right science.** Full run:
  52 items, 3 seed clusters, mean 4.87 steps, 12 parse failures, 66 tool
  failures, 135 schema normalisations, mean 99.5 s and 5569 generated
  tokens per item. Decomposition of the 35 non-accepted items: **7
  threshold-limited** (converged, recovered, full rank, rejected only by
  `corr_threshold = 0.98`) and **28 genuine model errors** — so 24 of 52
  items (46%) carried the correct science. The calibration calls say the
  same thing: **105 of 108 converged and reported a fit** (74 `Warning`,
  31 `Passed`, 3 hard failures), and **38 of 52 items reached a converged
  fit with r² ≥ 0.90** against 17 accepted. **The pre-registered
  decision rule (§13.4) cannot be applied as written** — it compares arm
  B against arm C, and arm C is single-turn with no executed tool and
  therefore no verified end-to-end outcome; the arm that actually tests
  the hypothesis is arm B vs arm D. On that comparison **the hypothesis
  is not supported**: arm B re-run on the repaired harness scores 0/52
  against arm D's 17/52, with non-overlapping CIs. Arm E vs arm D is
  +28.8 points but with overlapping CIs, so the pre-registered metric
  does not separate them either. **The boundary is sharper than the
  hypothesis:** the trained 1.5B model is perfect on the families it was
  taught (32/32) and scores zero on the family it was not (Arrhenius,
  0 of 448 SFT training items), while the large untrained model solves
  that excluded family unaided (2/20) and is then penalized by the
  threshold for a fit it got right. Training buys reliability on the
  curriculum; general capability buys reach beyond it; on this split
  the two do not overlap. Detail in §13.6.10.
  *(**SUPERSEDED** by the arm E re-run, later the same day: the +28.8
  points collapses to **+5.8**, and the "32/32" claim about the taught
  families becomes **20/32** — 20/20 on kinematics but 0/12 on kinetics,
  because the original harness could not expose the loop. §13.6.13.3a.)*
- **2026-12-11 — The programme's consolidated conclusion: the hypothesis
  is not supported, and the reason is sharper than the rule's wording.**
  The §13.4 rule cannot be applied as written (arm C is single-turn and
  has no verified end-to-end outcome); applied to the arms that carry the
  metric, it is **not satisfied** on any comparison. The load-bearing
  finding is that **the 1.5B base model is better at the scientific
  decision than the large untrained model and worse at acting on it** —
  20/20 vs 19/52 for finding the `R` fix, 0/20 vs 11/19 for holding it,
  4 vs 8 distinct action types. The cause is the observation format, not
  the science: `render_state` emits `{"action", "status"}` with no r²,
  tier or correlation, so a model cannot tell a sound-but-threshold-limited
  fit from a genuinely bad one and has no reason to keep the
  parameterisation that produced it. **The cheapest thing that closes this
  gap is not a bigger model and not more training — it is a fast policy
  that owns action selection**, and the System One audit trail shows the
  learned policy was *confidently wrong* (confidence 0.0000 in
  `calibration`) on the decisive step while the deterministic remediation
  layer made it right. Detail in §13.6.13.
- **2026-12-11 — Next experiment, and it is not a bigger model.** The
  highest-value cheap follow-up is a **state block carrying the
  calibration tier, the r² and the parameter correlation**, so that the
  re-plan is *inferable* from the observation rather than found by trial.
  It needs a re-run of **every** arm to stay like-for-like, which is why
  it is recorded as the next experiment rather than applied as a patch.
  Also open: the arm B `chat` control (closes the `cue`/`chat`
  prompt-format confound), arm 2 (SFT + GRG λ=0.1, judged on
  `args_exact`), the seed/domain-disjoint holdout from the 520
  trajectories, and a retrain of the SFT adapter on the centred
  curriculum so the model produces the centred form unaided.
- **2026-12-11 — Arm E's original artifact was overwritten by its own
  re-run, and the re-run confirms the original's Arrhenius behaviour.**
  The original `artifacts/bench_agent_sft.jsonl` (32/52, 8/12
  experiments) was deleted before the re-run — arm B's original was
  preserved as `bench_agent_base_ORIGINAL_HARNESS.jsonl` but arm E's was
  not, and that was an error in the launch procedure. The re-run is
  **deterministic** (temperature 0, same adapter, same prompt format), so
  the measurement is recoverable by re-running it — which is exactly what
  is happening — and the number in the table will come from the re-run
  rather than from the lost artifact. The re-run's first three items are
  all `arrhenius_001` and all `inconclusive`, **consistent with the
  documented original (Arrhenius 0/20)**. The cause of the slowness is
  also now understood: the SFT adapter's memorised Arrhenius plan
  includes `rate_identities: [["k","T","-k*C"]]` (the *kinetics* rate
  identity, on an Arrhenius item), which fails with `Invalid variable
  identifier: '-k*C'`, and a `calibration` with
  `free_params: ["A","Ea","R"]` and no `fixed_params`, which fails with
  `Missing data columns for variables ['A','Ea','R']`. **The adapter
  cannot produce the Arrhenius fix because it never saw an Arrhenius
  item** — which is the §13.6.13.3 finding reproduced in the trajectory
  rather than inferred from the score.
- **2026-12-11 — The centred-Arrhenius arm E run is a separate
  experiment on a patched corpus, and must not be cited as the arm E
  score.** `artifacts/bench_agent_sft_arrhenius_centred.jsonl` scored
  20/20 accepted, but it ran against
  `data/curated/sft.test.arrhenius_centred.jsonl`, whose *prompt itself*
  contains the centred form (`k_ref`, `B`, `T_ref`). The model copied
  the answer out of the prompt; the run measures prompt-following on a
  patched corpus, not scientific competence on the test split. It is
  reported in §13.6.3.5.1 as the curriculum-fix verification and is
  **excluded** from the arm table, the decision rule and every
  comparison in §13.6.13.
- **2026-12-11 — Two unit tests were asserting against a live artifact
  and failed for a reason that had nothing to do with the code.** The arm
  artifacts are rewritten in place by a re-run, and a benchmark in
  progress leaves a *partial* file behind; two tests hard-coded
  `n_items == 52` against `artifacts/bench_agent_sft.jsonl` and failed
  with `assert 4 == 52` while the re-run was at item 4. The fix is not to
  loosen the assertion but to make the test distinguish a **complete run**
  from a **partial one**: the structural invariant is asserted always, and
  the count assertions only on a 52-item run. `run_section1_arms.sh` now
  also **archives** an arm's previous artifact under a timestamp instead
  of deleting it, so a re-run can never destroy the measurement it
  replaces.
- **2026-12-11 — Arm D + System One completed the full 52-item split:
  26 accepted against arm D's 17.** `verified_success` **0.500**
  (CI [0.000, 0.750]), 12 repairs applied, 142 action overrides, 1 parse
  failure, **0 tool failures**, 153 schema normalisations, mean 5.94
  steps. The per-family breakdown is what gives the result its shape:
  **Arrhenius 11/20 against arm D's 2/20**, first-order kinetics **0/12
  against 1/12**, kinematics **15/20 against 14/20**.

  So the layer's effect is **+9 accepted items, almost all of it on the
  one family it repairs**, and it is **nil or slightly negative**
  elsewhere. That is the honest shape and it cuts against a broad
  reading of the layer: it is a **remediation layer**, not an improvement
  in general competence. The cost is visible too — 142 action overrides,
  and on a family where there is nothing to remediate an override is
  pure cost.

  The **0/12 experiments** figure also needs stating plainly, because it
  looks wrong until the two metrics are separated. The policy fixes the
  *parameterisation*, which makes an individual item's calibration
  identifiable; the four `arrhenius_001` experiments are unanswerable
  for a *different* reason — their reference solutions are posed in the
  unidentifiable form, so an experiment built on them cannot be accepted
  however good the fit is. **The policy fixes what it can fix and the
  ceiling stays where the corpus puts it.**

- **2026-12-11 — The arm E re-run exposed a second, more fundamental
  failure: the trained model has the *same* loop-collapse as the base
  model, on a family it was trained on.** On first-order kinetics — 72
  SFT calibration examples in the training split — the re-run scores
  **0/12**, not the 12/12 the original measurement claimed. All twelve
  kinetics items run the identical six-step pattern
  `dimensional_analysis × 6`, with byte-identical arguments, every
  step `Passed`.

  Arm B loops on the same family too, using two or three actions
  (nine of its twelve items run `simulation → stiffness_analysis →
  stiffness_analysis → simulation → simulation → simulation`; three run a
  three-action variant). **So the loop-collapse is a property of the
  observation format, not of the model's size.** `render_state` emits
  `{"action", "status"}` and nothing else, so a second identical call
  looks exactly like the first one.

  The mechanism is structural: the SFT objective is next-token
  likelihood on a single assistant turn. It has no term that rewards
  *advancing* the trajectory and no term that penalises *repeating a
  successful call*. A model trained this way learns what a good call
  looks like, not that a second identical call is worthless.

  **This voids the original arm E's 12/12 on kinetics for the same
  reason it voided arm B's 0/52** — the original measurement was taken
  on a harness whose prompt did not carry the tool schema, and the
  adapter supplied the schema from memory, but that harness had no
  mechanism to expose the repetition. Two arms, two opposite-looking
  original numbers, one shared cause: **the original harness was not
  like-for-like.** The re-runs are.

  **But the loop is family-specific, and the kinematics family proves
  it.** On `kinematics_velocity_001` the arm E re-run scores **20/20**
  with a **five-action** trajectory —
  `formulation → calibration → rank_candidates → dimensional_analysis →
  scale_audit → scale_audit` — byte-identical across items but **not** a
  loop. The model advances. So it is not that the 1.5B model cannot
  advance; it is that on the kinetics family it picks a first action
  that **succeeds** and then has no signal to move on.

  **This is the most favourable result SFT could have produced on this
  split, and it is worth stating precisely.** On kinematics — a family
  with a complete reference trajectory in the training split — the
  adapter produces the full five-action workflow, byte-identically, and
  every item is accepted. **The trained model *can* carry a multi-step
  trajectory to a verified outcome when the curriculum contains one.**
  What it cannot do is reach a family the curriculum excluded (Arrhenius
  0/20 — a knowledge gap) or escape a repeated successful call when the
  observation gives it no signal to (kinetics 0/12 — a harness gap).
  The two need different fixes: a retrain for the first, a state block
  for the second.

  **And the claim verifier caught my own overstatement.** The first
  version of the §13.6.13.3a claim said arm B "alternates between two"
  on kinetics. The artifact says three of its twelve items use a third
  action. The verifier failed on the claim, the claim was corrected to
  "two or three", and the verifier's threshold was set to the value the
  data actually supports. A prose number that cannot be regenerated
  will drift; this one now cannot.

- **2026-12-11 — The arm E re-run COMPLETED: 20/52, `verified_success`
  0.385 (CI [0.000, 1.000]), 4/12 experiments.** All five arms are now on
  the repaired harness, so every comparison in §13.6.13.1 is
  like-for-like. The final numbers:

  | | arm E re-run | arm D | arm B |
  | --- | --- | --- | --- |
  | accepted | **20/52** | 17/52 | 0/52 |
  | experiments | 4/12 | 1/12 | 0/12 |
  | Arrhenius | 0/20 | 2/20 | 0/20 |
  | kinetics | 0/12 | 1/12 | 0/12 |
  | kinematics | **20/20** | 14/20 | 0/20 |
  | parse failures | **0** | 12 | **0** |
  | tool failures | 100 | 66 | 259 |
  | distinct actions | 5 | **8** | 4 |

  **The margin against arm D collapses from the provisional +28.8 points
  to +5.8** — less than a third of the pre-registered 15-point threshold,
  with completely overlapping CIs. The pre-registered rule is **not
  satisfied** on any comparison.

  **But the shape of the result is the most interesting thing in the
  programme, and it is not a wash.** The trained model is
  **20/20 on kinematics** — the one family whose full reference
  trajectory is in the training split — carrying the complete five-action
  workflow to a verified outcome on every item. It is **0/20 on
  Arrhenius**, the family the split excluded, and **0/12 on kinetics**,
  the family the split included but whose *first* action succeeds and
  gives the model nothing to act on.

  So the correct statement of what training buys is: **training buys the
  curriculum, exactly and completely, and nothing else.** That is a real
  and useful result — the SFT adapter is not weak, it is *precise* — and
  it is a much stronger claim than the original 32/52, because it is
  backed by a per-family decomposition that the original could not
  produce.

  **And the original arm E's kinematics 20/20 was right.** The original
  measurement was void on kinetics and correct on kinematics, and the
  re-run reproduces it exactly. A void measurement and a wrong one are
  different things, and the re-run is what tells them apart.

- **2026-12-11 — The arm E re-run located the trained model's failure at the
  *argument* level, and the cause is a curriculum gap rather than a model
  limit.** The re-run's calibration calls were counted off the recorded
  trajectories: arm E emits **35 of 60** calibration calls with
  `free_params` and **none** with `fixed_params`, against arm D's
  **107 of 108** and **63**. Every one of arm E's 35 `Failed` calibrations
  carries the same error — `KeyError: "Missing data columns for variables
  ['A', 'Ea', 'R']"` — because **without `free_params` Rosolver fits
  every parameter named in `dims`**, so the model asks it to fit `A`, `Ea`
  and `R` from a table of observed `k` and `T`.

  The training data explains it exactly. The SFT train split contains
  **72 calibration examples and zero Arrhenius ones**; every one of them
  is for a family whose parameterisation is trivially enumerable, so
  every one carries an explicit `free_params` list. The adapter learned
  "a calibration call has a `free_params` field" as a **shape** and
  reproduces the shape on Arrhenius — but the Arrhenius parameterisation
  needs that field to *distinguish* which of `A`, `Ea`, `R` are observed,
  and that distinction was never in the training set.

  This is the family-level boundary one level down. At the action level
  the adapter generalises (52/52 `action_match`, including 20/20 on the
  untrained family); at the argument level it does not. The practical
  consequence is narrow and actionable: the missing piece is **one
  field**, and it is exactly the field a deterministic remediation layer
  supplies — which is why arm D + System One reaches 11/20 on Arrhenius
  where arm D alone reaches 2/20 and arm E reaches 0/20. It also means
  the fix is a **retrain on the centred curriculum**, not a bigger model.

- **2026-12-11 — A completion gate now makes the "is this citable?"
  question mechanical.** `scripts/section1_gate.py` checks the five
  things that have to hold before a Section 1 number may be cited: no
  absolute local paths in the three documents, no broken relative links,
  no benchmark still running, every arm's artifact a **complete 52-item
  run**, and **every checkable §13.6.13 number matching the recorded
  artifacts**. The last of these is `scripts/verify_section1_claims.py`,
  which exists because a prose number cannot be regenerated and can
  therefore drift silently — it asserts the per-family accepted counts,
  the Arrhenius fix profile, the distinct-action counts, the
  protocol-cost counters and the single-turn arm E breakdown against the
  data. It already caught one: §13.6.13.3 had arm D's kinetics family
  as 0/12 when the artifact says 1/12, and the kinematics figure was
  15/20 when it is 14/20. The arm-completeness check can be waived with
  `--allow-incomplete` while a run is in progress. The stray-process
  check was added because the two arms were running concurrently at the
  time, and it correctly reported them.

- **2026-12-09 — SubQ arm A/C prompt-only run (52 items) is void.** Result was
  0/52 `valid_json`, but 51/52 responses were empty strings and the remaining
  one was truncated at a 160-token cap. This is a harness/decoding failure, not
  a model result. Conclusion: do not cite `artifacts/bench_subq_test.summary.json`
  as evidence. Next step: rerun with `MAX_NEW_TOKENS=1024` and inspect
  `backend_meta`; if outputs are still empty, the response shape is wrong and
  needs one recorded raw body to fix.
- **2026-12-10 — SubQ smoke 2: root cause is reasoning tokens, plus a dataset
  label defect.** Raising the cap to 1024 turned 2/5 items into valid JSON; the
  other 3 returned `status=incomplete, reason=max_output_tokens` with
  `reasoning_tokens == output_tokens == 1024`, i.e. the model thought until the
  budget ran out. Both completed items chose the **correct** action, but wrote
  it as `{"tool": "check_dimensions"}` / `{"tool": "calibrate"}` — the short
  names the prompt actually lists — while the reference labels use
  `{"action": "dimensional_analysis"}` and `{"tool":
  "rosolver_check_dimensions"}`. Verified across all splits: no prompt ever
  offers a `rosolver_*` name, and `rank_candidates` is labelled
  `rosolver_calibrate` in 88/88 items. Conclusion: this split cannot be used for
  arm A/C until (a) the budget/effort is fixed and (b) the prompt or the labels
  share one tool vocabulary. Harness now normalizes tool names to actions and
  rescores offline (`--rescore`), which lifts the smoke run to 2/2 on the
  non-empty responses. Next: rerun with `MAX_NEW_TOKENS=4096`, optionally
  `REASONING_EFFORT=low`, then run the full 52.
- **2026-12-10 — Agent loop smoke test passes end to end.** With the SFT
  adapter, the first two test items ran the correct three-step sequence
  (dimensional_analysis → formulation → calibration) with valid arguments,
  zero parse failures and zero tool failures; the calibration was graded from
  its real result (r2 = 0.99919, converged). Both items came back
  `inconclusive` — the same status the reference plan gives on those
  experiments, because the Arrhenius parameters are not jointly identifiable.
  Conclusion: the `inconclusive` status is the evaluator refusing an
  unsupported claim, not a harness defect. Report the decision breakdown
  alongside `verified_success`.
- **2026-12-10 — Multi-step harness built and validated against the reference
  plan.** [`scripts/rsrc_agent_harness.py`](../scripts/rsrc_agent_harness.py)
  executes real Rosolver calls, feeds the real results back as structured
  state in the corpus's own `Actions already taken:` format, and grades the
  trajectory with the repo's deterministic evaluator. Three integration
  defects were found and fixed (observation `$ref` placeholders were not
  executable; corpus action names did not match the adapter; the result
  digest dropped the calibration metrics the evaluator reads). Executing the
  curated reference plan over all 12 distinct test experiments yields **8/12
  verified successes**: 4/4 `kinematics_velocity_001` and 4/4
  `first_order_kinetics_ode_001` accepted, 4/4 `arrhenius_001` **inconclusive**
  because the Arrhenius parameters are not jointly identifiable. Conclusion:
  the harness can produce a verified success and preserves the repo's
  `inconclusive` status where evidence does not support a claim. **8/12 is the
  ceiling for arms B, D and E** — a perfect planner cannot beat it on this
  split, because the limitation is in the corpus/evaluator, not the model.
  Remaining work: build the seed/domain-disjoint holdout, and give the
  `report` action a Rosolver project ledger so the final step is exercised.
- **2026-12-10 — Arrhenius re-run of arm E against the fixed curriculum
  (§13.6.3.5.2).** `scripts/patch_arrhenius_calibration.py` rebuilds the
  Arrhenius items of a curated split with the centred parameterisation;
  `rerun_arrhenius_arm_e.sh` runs arm E against that split for the Arrhenius
  section only (20 items, 4 experiments). Three successive outcomes, each
  informative:
  1. **Patch only the calibration target → still `inconclusive`.** The
     adapter reproduces `free_params: ["A","Ea","R"]` **from its weights**,
     regardless of the prompt. Patching the curriculum alone does not change
     the model's behaviour.
  2. **Patch the prompt's `variables` block on *every* Arrhenius item →
     `rejected` (r2 = -0.0026).** The adapter *did* adopt the new vocabulary
     (`free_params: ["k_ref","B"]`) but wrote `k = k_ref*exp(B/T)` — dropped
     the centring term and flipped the sign. `identifiable: True`: the
     parameterisation is sound, only the expression is wrong. This is the
     key capability finding: the model learned the *vocabulary* from the
     prompt but not the *algebraic form*.
  3. **Deterministic equation repair → `accepted`.**
     `rsrc_agent_harness._repair_equation` fixes the equation when the
     arguments already declare the centred free parameters, taking `T_ref`
     from an explicit argument, the equation itself, or the mean of the
     observed temperature range. All 4 experiments then grade `accepted`
     with r2 = 0.9859–0.9994 and parameter recovery 0.1–0.5%.
  Two bugs found and fixed along the way: the `T_ref` lookup failed silently
  because the harness rewrites `data_path` to a **CSV cache** while the
  reader was parquet-only, and `back_transform_centred` read `T_ref` from
  the *recorded* (unrepaired) equation instead of the data. Re-grading all
  52 original arm E items with the repaired harness changes **0 decisions**
  (32 accepted / 20 inconclusive, unchanged), so the recorded numbers stand.
  **Caveat:** the repair is a *harness* fix, not a *model* fix — it shows the
  problem is answerable in the well-posed form, not that the 1.5B model can
  write the centred form unaided. A retrain on the patched split is needed
  for that claim.
  **Gotcha found during this work:** the benchmark harness is **resumable** —
  it skips `(item, sample)` pairs already in the output file and prints
  `Resuming: N (item, sample) pairs already done`. A second invocation of
  the re-run script printed the same 20/20 summary while executing **zero**
  new items, leaving the previous artifact untouched. The re-run script now
  clears the output first unless `RESUME=1` is set. Check for a "Resuming"
  line in any arm's log before trusting its summary.
- **2026-12-10 — The `arrhenius` curriculum fix: temperature centring
  (§13.6.3.5.1).** [`docs/REFS.md`](../docs/REFS.md) supplies the missing half
  of the fix: making `Ea/R` the free parameter removes the rank deficiency
  but leaves `A` and `B` correlated at r = 0.9855, still above Rosolver's
  0.98 cut. Recentring on a reference temperature —
  `k = k_ref*exp[-B*(1/T - 1/T_ref)]`, `T_ref = 444.78 K` — drops the
  correlation to **0.4979** and the condition number to **1.73**, and the
  real `rosolver_calibrate` tool returns `statistically_supported`
  (rank 2/2, identifiable True). It also repairs the uncertainty: the
  3-param form's `Ea` CI had collapsed to a degenerate point and its `R` CI
  *excluded* the true value, whereas the centred CIs are finite and bracket
  the truth. End to end through the repo's evaluator, all 4
  `arrhenius_001` experiments flip `inconclusive → accepted` with parameter
  recovery 0.1–0.5%. Two implementation notes: the back-transform
  `A = k_ref*exp(B/T_ref)` must be applied before the evaluator's
  name-matched recovery check (naming the centred coefficient `A` is wrong —
  `A` then means `k(T_ref) ≈ 1349`, giving 84–92% error), and `T_ref` must
  be **inlined into the equation string** because Rosolver's `constants`
  argument does not satisfy a symbolic constant inside a fitted equation
  (`KeyError: Missing data columns for variables ['T_ref']`). Consequence:
  the ceiling is **8/12 on the corpus as it stands** (the correct
  denominator for the recorded arm B/E numbers) and **12/12 on a rebuilt
  corpus**. The evaluator is not to be loosened — its refusal is correct.
- **2026-12-10 — The `arrhenius` identifiability rejection is correct; the 8/12
  ceiling stands (§13.6.3.5).** The evaluator's `inconclusive` on all 4
  `arrhenius_001` experiments is a true structural verdict, not a threshold
  artefact: in log space `k = A*exp(-Ea/(R*T))` becomes
  `ln k = ln A - (Ea/R)/T`, a rank-2 design matrix for any data, so `Ea` and
  `R` can never be jointly identified from `k(T)` alone (Jacobian rank 2 < 3,
  `corr(Ea,R) = -1.0000`; scaling both by a common factor gives bit-identical
  predictions). The 5% "recovery" was the corpus's `R ∈ [8.0, 8.5]` bound
  pinning `R` by fiat — re-running with `R ∈ [1,100]` leaves the fit quality
  identical but sends the parameters down the degenerate ridge
  (`Ea=1306.7, R=1.5843`, `Ea/R = 823.36` still exact). A 2-parameter
  reformulation (`k = A*exp(-B/T)`) is well-conditioned (rank 2/2, cond
  11.7) and recovers `A` to 0.42% and `B = Ea/R` to 0.18%, but is still
  flagged at `corr(A,B) = 0.9855 ≥ 0.98` — a data-range effect
  (`corr(1/T, ln k) = -0.9997` over 304–600 K), not a structural failure.
  **Consequences:** the 8/12 ceiling is the correct denominator for arms
  B/D/E (arm E is *at* the ceiling); the defect is in the curriculum, not the
  grading logic, and belongs in the dataset defect list in §13.6.4.1; and the
  evaluator must **not** be loosened — its refusal is what separates a
  supported law from a fitted curve.
- **2026-12-10 — Arms B and E complete the harness runs (§13.6.3.3).** Arm B
  (1.5B base, `cue`): **0/52**, 39 parse failures + 78/78 tool failures — the
  base model fails at the protocol layer (describes arguments in prose, uses
  the problem schema `variables` instead of the tool schema `dims`), not the
  science layer. Arm E (1.5B + SFT, `chat`): **32/52 items, 8/12 experiments
  fully accepted — exactly the reference-plan ceiling**, 0 parse failures,
  312/312 tool calls executed. The apparent mid-run decision "flip" is the
  test file's seed-family grouping, verified by re-grading all 52 trajectories
  with current code (0 decisions changed). Two follow-ups flagged: arm D
  (SubQ + harness) is the load-bearing run for the central hypothesis, and the
  `arrhenius` identifiability rejection sets the 8/12 denominator for every
  arm and needs a verdict (§13.6.3.5).
- **2026-12-10 — Arm A (1.5B, no adapter, `cue`) completes: 4/52
  `action_match`, 4/52 `valid_json`, 0/52 `args_exact`.** The untrained local
  model essentially never emits a JSON tool call — it names the tool in prose
  and keeps talking, hitting the 512-token cap on 37/52 items. It does have
  latent competence (all 4 hits are `calibration`; it also names `simulation`
  and `stiffness_analysis` correctly) but is biased toward `formulation`
  (8/12 `dimensional_analysis` items) and toward `validate_results` on the two
  unreachable labels (16/16). Conclusion: the prompt-only floor for a 1.5B
  model is near zero on this contract, while the SubQ API arm reaches 26/52 on
  the same items and prompt. The untrained-model gap between "small" and
  "unknown-size API" is therefore real, and **neither** untrained arm comes
  close to the SFT arm.
- **2026-12-10 — The `past_key_values` deprecation warning was a bug, not a
  slowdown.** The cached decoder emitted one `FutureWarning` per generated
  token. A/B timing of 40 cached forward passes: `cache=` 1.602 s vs
  `past_key_values=` 1.567 s — a 2% difference, i.e. noise against a ~40
  ms/token MPS forward pass. It was **not** the cause of arm E's 46.8 s/item
  latency. But it had to be fixed anyway: the old kwarg is removed in
  transformers 5.40, and 64 warnings per generation buried the per-item
  progress lines in long runs. Root cause: `PeftModelForCausalLM.forward`
  takes `**kwargs` and does not list `cache` explicitly, so the decoder's
  `inspect.signature` probe concluded "no `cache` support" and selected the
  deprecated path on every call. Fixed by treating a `VAR_KEYWORD` parameter
  as accepting `cache=`, and by reading `out.cache` instead of the deprecated
  `out.past_key_values` alias property. Verified: **64 FutureWarnings → 0**,
  output byte-identical, cached and uncached paths still agree token-for-token.
- **2026-12-10 — Arm E (1.5B + SFT LoRA) scores 52/52 `action_match`, 44/52
  `args_exact`.** `valid_json` 52/52, macro F1 0.875, every action at F1 1.000,
  every domain and every seed cluster at 52/52. Against the untrained SubQ arm
  (26/52 `action_match`, 0/52 `args_exact`) this is a decisive gap, and it is
  the first arm to be scored on the 16 items whose labels the prompt cannot
  express. Conclusion: **the label space is learnable from 448 supervised
  examples by a 1.5B model, while it is not inferable from the prompt by an
  untrained model.** This supports the "specialised training helps" half of the
  research programme, but it does **not** test the central hypothesis, which is
  about a small model *with the full harness* beating a large untrained model on
  multi-step verified problem solving. That requires arms B and D and the
  multi-step harness.
- **Two ceilings discovered, both in the data, not the model.** (a) `scale_audit`
  and `rank_candidates` are unreachable from the prompt vocabulary (see
  13.6.4.2) — fixed for the SFT arm by supervision, not by the prompt; (b)
  `args_exact` on the remaining 8 misses requires reproducing the instance's
  exact sampled `operating_envelope` bounds, which are not derivable from the
  prompt (see 13.6.1.1). Both must be fixed in the dataset before any arm can
  be compared on a saturated metric.
- **2026-12-10 — Local decoding is 25× faster with a KV cache.** The manual
  decoder (needed because `model.generate` hard-asserts on this MPS/vocab
  combination) originally re-ran the full sequence per token: 161–486 s per
  item. Feeding one token at a time with `past_key_values` gives 11.0 s on the
  same item with a token-for-token identical greedy output. Local arms are now
  minutes, not hours.
- **2026-12-10 — Arm 1 (pure SFT, 448 items, 3 epochs, 84 steps) trained
  successfully.** Train token accuracy 0.794 → 0.961, teacher-forced validation
  loss 0.1836 / token accuracy 0.935. Wall clock was ~2h15m on MPS, roughly 6×
  the earlier 22-minute estimate — the full-split sequences are much longer than
  the 128-sample mini-run, and no KV cache is used in the SFT loop. Adapter is
  71 MB (`artifacts/sft_full_pure/final_adapter`). Held-out generation
  evaluation is running with the same harness and scorer used for the SubQ arm.
  Conclusion so far: the supervised path trains stably and converges; whether
  it beats the untrained external model on *reachable* labels is what the
  pending evaluation answers.
- **2026-12-10 — SubQ full test run (52 items) completes: 26/52 = 50.0%
  `action_match`, CI [0.400, 0.750] clustered on 3 seeds.** `valid_json`
  50/52, `args_exact` 0/52, zero empty outputs, ~9.8 s/item. Interpretation:
  the external model **can** emit a syntactically valid tool call on demand and
  gets 4 of the 6 reachable actions essentially right
  (`calibration`, `simulation`, `formulation`, `stiffness_analysis` all F1 ≥
  0.86). The failure is concentrated, not diffuse: 16 of 26 misses are the two
  labels that the prompt vocabulary makes unreachable, and 17 of 26 misses are
  the single distractor `validate_results`. Against the 36/52 reachable ceiling
  the model scores 72.2%. Conclusion: **prompt-only tool calling on this split
  is largely a vocabulary problem, not a reasoning-capability problem.** The
  dataset must be fixed before this number can discriminate between arms A and
  C. Next step: fix the label vocabulary, then rerun this arm and run the local
  base model on the identical item set and prompt format.
- **2026-12-10 — SubQ smoke 3: harness is now valid.** `REASONING_EFFORT=low`
  with `max_output_tokens=4096` gives 5/5 valid JSON, 0 empty outputs, 3/5
  action match, 3.7 s/request. Both misses selected `validate_results`, which
  every prompt offers and which no reference target ever uses. The SubQ arm is
  ready to run on the full 52-item test split.
- **Reachability:** 8/52 test items are labelled `scale_audit`, whose only
  reference tool name (`rosolver_check_scales`) is absent from every prompt, so
  the ceiling on this split is ~84.6% `action_match`, and `validate_results` /
  `report` are unavoidable distractors. Record SubQ and local numbers against
  that ceiling, and fix the vocabulary before using this split for the hypothesis.
- No conclusion yet on local vs API, small vs large, or the central hypothesis.
- **2026-12-11 — System One: the live run graded `inconclusive`, and the fix is
  now verified end to end (§13.6.6).** The repo's intended architecture
  (ROADMAP §10.3) is that the **policy model selects the next computational
  action** and the LLM only supplies arguments and explanations. The live
  integration did not implement that: System One's decision was advisory and
  was discarded, so the policy had no authority. Separately, the offline
  corpus contains **zero** transitions in which a calibration `Warning` is
  followed by another `calibration` (post-Warning labels are only `report` /
  `rank_candidates` / `scale_audit`), and `src/rsrc/training/reward.py`
  scores a `Warning` as a soft pass (0.5) with no repair term at all — so
  the learned policy cannot re-plan, by construction. Four fixes: (1) a
  deterministic remediation layer in System One; (2) System One's own
  temperature-centred Arrhenius reparameterisation, because the SFT train
  and validation splits contain **no Arrhenius family at all** (0/448 and
  0/52) and the 1.5B model provably cannot write the identifiable form; (3)
  `--system-one-enforce`, giving the policy the authority the roadmap
  grants it; (4) two silent grading bugs — the result digest read
  top-level `r2` instead of `metadata.metrics.r2`, and a repaired
  calibration inherited `mode: "rank_candidates"` so Rosolver *ranked*
  instead of *fitting* and returned no metrics ("calibration produced no
  r2 metric"). A 4-item live run on the **original corpus** now grades
  4/4 `accepted` (r2 = 0.99919, n_params = 2, max|r| = 0.4989,
  identifiable = True, recovery 0.42%) with the remediation firing on every
  item and the trajectory taking the shape
  `calibration (Warning) → calibration (repaired, Passed) → rank_candidates
  → scale_audit`. Re-grading the 52 original arm E items and the 20
  centred-Arrhenius items with the changed harness and evaluator changes
  **0 decisions**, so the previously recorded arm numbers stand.
  **Honest reading of the headline metric:** `action_accuracy: 1.000` is
  *imitation* accuracy, not outcome accuracy — the same metrics file reports
  `discovery_success_rate: 0.574`, because the corpus itself ends in
  `accepted` only 57% of the time. The remediation layer is what turns the
  policy from a faithful imitator into something that can succeed. The
  repair is a **policy** fix, not a **model** fix; retraining the SFT
  adapter on the centred curriculum is still open.
- **2026-12-11 — System One: full Arrhenius run confirms 20/20 `accepted` on
  the *original* corpus (§13.6.6).** The 4-item smoke run scaled to the full
  20-item Arrhenius section (4 experiments × 5 seeds):
  `verified_success: 1.000`, `decisions: {'accepted': 20}`, 0 parse failures,
  0 tool failures, 20 repairs applied, 40 action overrides, mean 59.0 s/item.
  The 40 `calibration` calls for 20 items are the signature of the repair —
  every item calibrates twice, once with the model's own unidentifiable
  3-parameter form and once with the policy's centred form. Per experiment
  (not per item — the 20 items are 5 seeds of 4 experiments):
  **arm E alone 0/20 items / 0/1 experiment; arm E on the centred curriculum
  20/20 / 1/1; System One on the original corpus 20/20 / 1/1.** The third
  row is the load-bearing result: the fast policy reaches the same verified
  outcome as the rebuilt curriculum *without* the curriculum fix, because it
  supplies the reparameterisation itself. `scripts/compare_system_one_runs.py`
  reproduces the comparison. New regression tests:
  `tests/unit/test_system_one_enforcement.py` (4 tests covering the
  enforcement wiring — System One's action wins over the model's, the
  directive reaches the re-prompted model, the repair reaches the executed
  tool call, and a repaired call is never left ranking-shaped) and 4 more in
  `tests/unit/test_agent_harness_arrhenius.py` for the fit-mode
  normalisation. **Verification: 97 passed, 0 failed** (two independent
  full-suite runs), `py_compile` clean, ruff clean on every file I added or
  rewrote, mypy clean on the files I rewrote, zero absolute local paths in
  the docs.
- **2026-12-11 — The programme is complete and the final table stands:
  all five arms on the repaired harness.** Arm E's re-run finished at
  **20/52**, `verified_success` **0.385** (CI [0.000, 1.000]), **4/12
  experiments**; arm D + System One at **26/52**, 0.500 (CI [0.000,
  0.750]), 0/12 experiments; arm D at **17/52**, 0.327 (CI [0.083,
  0.700]), 1/12; arm B at **0/52**, 0.000 (CI [0.000, 0.000]), 0/12.

  **The pre-registered rule is not satisfied on any comparison**, and the
  arm that actually tests the hypothesis — arm B against arm D — fails by
  **−32.7 points** with non-overlapping CIs. Arm E against arm D is
  **+5.8 points** with overlapping CIs, well inside the 15-point
  threshold. **The hypothesis is not supported.**

  But the programme's real finding is finer than the verdict, and it is
  the per-family decomposition that carries it:

  | | Arrhenius (not taught) | Kinetics (taught) | Kinematics (taught) |
  | --- | --- | --- | --- |
  | arm B (1.5B base) | 0/20 | 0/12 | 0/20 |
  | arm E (1.5B + SFT) | **0/20** | **0/12** | **20/20** |
  | arm D (large untrained) | **2/20** | **1/12** | 14/20 |
  | arm D + System One | **11/20** | 0/12 | **15/20** |

  **Three arms, three different failures, one shared cause.** Arm B finds
  the right science and cannot act on it. Arm E learns the right workflow
  and cannot decide when the workflow has finished. Arm D decides well
  enough to *reach* the excluded family and is then penalized by a
  threshold for a fit it got right. Every one of them is shown only
  `{"action", "status"}`, and that is what stops each of them from
  finishing.

  **And the single cheapest result is the fast policy's:** +9 accepted
  items over the same large model, almost all of it on the family it
  repairs, at 0.0395 ms a decision. The state-block change — carrying the
  calibration tier, the r² and the parameter correlation into the
  observation — is the next experiment, and it needs a re-run of every
  arm to stay like-for-like. **Verification: 184 passed, 0 failed**;
  `scripts/section1_gate.py` exits 0 (no absolute paths, no broken links,
  no benchmark left running, every arm a complete 52-item run, every
  cited §13.6.13 claim matching the artifacts); ruff and mypy clean.
- **2026-12-11 — Solver selection studied and wired.** Rosolver 0.6.0 adds
  a deterministic **Problem Structure Analyzer** that classifies a problem
  (LP, MILP, QP, MIQP, QCQP, NLP, MINLP, feasibility, equation system)
  across structure, variable types, convexity and differentiability and
  emits ordered solver recommendations, plus an ODE **stiffness** path that
  recommends `Radau`/`BDF` or `RK45`/`ssprk3` from the Jacobian spectrum.
  The study, the full dispatch table and the honest limits (Rosolver
  *recommends* optimisation solvers, it does not bundle them; only SciPy is
  an actual backend) are in [`docs/SOLVER_SELECTION.md`](SOLVER_SELECTION.md).
  Two actions were wired — `problem_classification` →
  `rosolver_classify_problem` and `expression_classification` →
  `rosolver_classify_expression` — with schemas derived from Rosolver's own
  `TOOL_SPECIFICATIONS`. Because Rosolver only recommends, **RSRC owns the
  environment**: `src/rsrc/adapters/solvers.py` maps every recommendable
  name to its import module, pip packages and licence, probes what is
  installed, and returns `dispatch` / `install_required`; `rsrc solvers
  {list,probe,install,select}` is the CLI. The capability is present but
  the harness still shows the model only `{"action", "status"}`, so **MUST
  TODO #1 is a prerequisite for the agent to use it**. The probe
  [`scripts/solver_selection_probe.py`](../scripts/solver_selection_probe.py)
  pins nine structural cases and two ODE cases and exits non-zero on drift.
