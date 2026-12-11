#!/usr/bin/env python3
"""Model-agnostic RSRC benchmark harness (prompt-only arms A/C).

Replaces the ad-hoc shell benchmark with one path for every backend so results
are comparable:

- shared prompt construction (``scripts/rsrc_prompts.py``)
- shared scoring (``scripts/eval_adapter_section1.py``)
- resumable JSONL output, raw generations kept for offline rescoring
- per-action / per-domain metrics with clustered bootstrap CIs
- backends: local HF (optional LoRA adapter) and the SubQ HTTP API

The current scope is single-turn next-action prediction on RSRC SFT items. It
does NOT execute Rosolver tools or grade final answers, so it measures arm A/C
(prompt only), not the full tool-loop hypothesis.

Examples:
    # Local base model, chat template, full test split
    .venv/bin/python scripts/benchmark_rsrc.py --backend local \
        --model Qwen/Qwen2.5-Coder-1.5B-Instruct --split test --prompt-format chat

    # Local SFT adapter
    .venv/bin/python scripts/benchmark_rsrc.py --backend local \
        --model Qwen/Qwen2.5-Coder-1.5B-Instruct \
        --adapter artifacts/sft_full_pure/final_adapter --prompt-format chat

    # SubQ API
    SUBQ_API_KEY=... .venv/bin/python scripts/benchmark_rsrc.py \
        --backend subq --model subq-savant-1.4 --prompt-format cue

    # No model load: inspect prompts/requests
    .venv/bin/python scripts/benchmark_rsrc.py --backend local --dry-run --limit 2
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

# The rsrc package lives under src/ and is not installed in every environment.
SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from eval_adapter_section1 import (  # noqa: E402
    action_metrics,
    extract_target,
    load_split,
    predicted_action,
    score,
)
from rsrc_prompts import build_chat_prompt, build_prompt_text  # noqa: E402

REPO_ROOT = SCRIPTS_DIR.parent
SPLIT_FILES = {
    "train": REPO_ROOT / "data" / "curated" / "sft.train.jsonl",
    "validation": REPO_ROOT / "data" / "curated" / "sft.validation.jsonl",
    "test": REPO_ROOT / "data" / "curated" / "sft.test.jsonl",
}
SUBQ_URL = os.environ.get("SUBQ_URL", "https://api.subq.ai/v1/responses")


# ---------------------------------------------------------------------------
# Prompting
# ---------------------------------------------------------------------------

def build_prompt(item: dict[str, Any], prompt_format: str, tokenizer) -> str:
    if prompt_format == "chat":
        if tokenizer is None:
            raise ValueError("prompt_format='chat' requires a tokenizer")
        return build_chat_prompt(tokenizer, item)
    return build_prompt_text(item, prompt_format=prompt_format)


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------

class LocalBackend:
    def __init__(self, model_id: str, adapter: str | None, device: str, kv_cache: bool = True):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device
        self.kv_cache = kv_cache
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
        if adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter)
        self.model = model.to(device).eval()

    def _forward_with_cache(self, inputs, past):
        """Forward pass with a KV cache, across transformers 4.x and 5.x.

        transformers 5.x renamed ``past_key_values`` to ``cache``. Passing the
        old name still works but trips a ``@deprecate_kwarg`` decorator on
        ``Qwen2ForCausalLM.forward``, which emits a FutureWarning *per call* --
        one warning per generated token. The old name is also removed in
        transformers 5.40.

        The cache must be passed as ``cache=`` even though ``PeftModel`` does
        not list it explicitly: ``PeftModelForCausalLM.forward`` accepts
        ``**kwargs`` and forwards them to the wrapped model, so ``cache=``
        reaches ``Qwen2ForCausalLM.forward`` intact. Probing the signature for
        a literal ``cache`` parameter is therefore the wrong test -- it
        returns False for PEFT-wrapped models and silently selects the
        deprecated path.
        """
        model = self.model
        base = getattr(model, "base_model", model)
        forward = getattr(model, "forward", None)
        if forward is None:
            forward = base.forward
        try:
            params = inspect.signature(forward).parameters
        except (TypeError, ValueError):
            params = {}
        accepts_cache = "cache" in params or any(
            param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values()
        )
        if accepts_cache:
            return model(input_ids=inputs, cache=past, use_cache=True)
        return model(input_ids=inputs, past_key_values=past, use_cache=True)

    def _cache_from_output(self, out):
        """Extract the cache object from a forward pass.

        ``out.past_key_values`` is a deprecated alias *property* in transformers
        5.x; reading it logs a deprecation warning. ``out.cache`` is the
        canonical attribute and is what the 5.x models populate.

        The fallback reads the legacy name only when the output class does not
        declare ``cache`` at all -- otherwise a ``None`` cache would still
        trigger the deprecated property on 5.x.
        """
        if "cache" in getattr(out, "__dataclass_fields__", {}) or hasattr(out, "cache"):
            return getattr(out, "cache", None)
        # 4.x models expose ``past_key_values`` as a real field.
        return getattr(out, "past_key_values", None)

    def generate(self, prompt: str, max_new_tokens: int, temperature: float, seed: int) -> tuple[str, int]:
        """Greedy/sampled decode with a KV cache.

        ``model.generate`` hard-asserts on this MPS + 151936-vocab combination
        (Metal rejects the temporary NDArray allocation), so decoding is done by
        hand. The non-cached version re-ran the full sequence for every token,
        which cost ~220 s per item; feeding one token at a time with
        ``past_key_values`` keeps the forward pass O(1) per token.
        """
        torch = self.torch
        self.torch.manual_seed(seed)
        ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
        eos_id = self.tokenizer.eos_token_id
        new_ids: list[int] = []
        depth = 0
        started = False

        past = None
        cur = ids
        for _ in range(max_new_tokens):
            with torch.no_grad():
                if self.kv_cache:
                    out = self._forward_with_cache(cur, past)
                    past = self._cache_from_output(out)
                else:
                    out = self.model(input_ids=cur)
                logits = out.logits[:, -1, :]
            if temperature <= 0:
                next_id = int(torch.argmax(logits, dim=-1).item())
            else:
                probs = torch.softmax(logits.float() / temperature, dim=-1)
                next_id = int(torch.multinomial(probs, num_samples=1).item())
            if next_id == eos_id:
                break
            new_ids.append(next_id)
            if self.kv_cache:
                cur = torch.tensor([[next_id]], device=ids.device, dtype=ids.dtype)
            else:
                ids = torch.cat([ids, torch.tensor([[next_id]], device=ids.device)], dim=1)
                cur = ids
            for ch in self.tokenizer.decode([next_id], skip_special_tokens=True):
                if ch == "{":
                    depth += 1
                    started = True
                elif ch == "}" and started:
                    depth -= 1
            if started and depth == 0:
                break
        return self.tokenizer.decode(new_ids, skip_special_tokens=True).strip(), len(new_ids)

class SubQBackend:
    """Minimal SubQ Responses API client with retries."""

    def __init__(self, model_id: str, api_key: str, timeout: float = 60.0, retries: int = 3,
                 reasoning_effort: str | None = None):
        if not api_key:
            raise ValueError("SUBQ_API_KEY is not set")
        self.model_id = model_id
        self.api_key = api_key
        self.timeout = timeout
        self.retries = retries
        self.reasoning_effort = reasoning_effort
        self.tokenizer = None  # used only for chat-template prompt building
        self.last_meta: dict[str, Any] = {}

    def generate(self, prompt: str, max_new_tokens: int, temperature: float, seed: int) -> tuple[str, int]:
        payload_obj: dict[str, Any] = {
            "model": self.model_id,
            "input": prompt,
            "temperature": temperature,
            "max_output_tokens": max_new_tokens,
        }
        if self.reasoning_effort:
            payload_obj["reasoning"] = {"effort": self.reasoning_effort}
        payload = json.dumps(payload_obj).encode()
        last_error = None
        for attempt in range(self.retries):
            req = urllib.request.Request(
                SUBQ_URL,
                data=payload,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    body = json.loads(resp.read().decode())
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_error = exc
                time.sleep(2 ** attempt)
                continue

            text = self._extract_text(body)
            usage = body.get("usage") or {}
            out_tokens = usage.get("output_tokens")
            self.last_meta = {
                "status": body.get("status"),
                "incomplete_details": body.get("incomplete_details"),
                "usage": usage,
                "top_level_keys": sorted(body.keys()),
                "output_item_types": [it.get("type") for it in (body.get("output") or [])],
                "reasoning_item_types": [
                    c.get("type")
                    for it in (body.get("output") or []) if it.get("type") == "reasoning"
                    for c in (it.get("content") or []) if isinstance(c, dict)
                ],
                "text_len": len(text),
            }
            return text, int(out_tokens or 0)
        raise RuntimeError(f"SubQ request failed after {self.retries} attempts: {last_error}")

    @staticmethod
    def _extract_text(body: dict[str, Any]) -> str:
        if isinstance(body.get("output_text"), str) and body["output_text"].strip():
            return body["output_text"].strip()
        chunks: list[str] = []
        for item in body.get("output") or []:
            item_type = item.get("type")
            if item_type == "message":
                for content in item.get("content") or []:
                    if not isinstance(content, dict):
                        continue
                    text = content.get("text")
                    if isinstance(text, str):
                        chunks.append(text)
            elif item_type == "output_text" and isinstance(item.get("text"), str):
                # Some deployments flatten message content to the top level.
                chunks.append(item["text"])
        return "".join(chunks).strip()


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def bootstrap_ci(values: list[float], clusters: list[str], n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """Cluster bootstrap CI (resample seeds, not individual items)."""
    if not values:
        return (float("nan"), float("nan"))
    by_cluster: dict[str, list[float]] = {}
    for v, c in zip(values, clusters, strict=False):
        by_cluster.setdefault(c, []).append(v)
    keys = list(by_cluster)
    if len(keys) == 1:
        return (sum(values) / len(values), sum(values) / len(values))
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        sample: list[float] = []
        for _ in range(len(keys)):
            sample.extend(by_cluster[rng.choice(keys)])
        means.append(sum(sample) / len(sample))
    means.sort()
    lo = means[int(0.025 * len(means))]
    hi = means[int(0.975 * len(means)) - 1]
    return (lo, hi)


def _build_calibration_repair(
    steps: list[Any],
    *,
    data_root: Path,
) -> dict[str, Any] | None:
    """Build a repaired, identifiable calibration from the last failed one.

    Returns the repaired ``equation`` / ``free_params`` / ``bounds`` (plus the
    reference temperature) or ``None`` when no repair applies.

    The repair is owned by System One rather than the governing LLM because
    the LLM was never trained on the identifiable form: the SFT corpus
    contains no Arrhenius family at all, so asking it to reparameterise
    produces the identical broken call. A deterministic policy can own this
    repair -- it costs 0.04 ms and Rosolver verifies the result.
    """
    from rsrc.training.system_one import repair_calibration_arguments

    calibration_args: dict[str, Any] | None = None
    for step in steps:
        if getattr(step, "action", None) != "calibration":
            continue
        arguments = getattr(step, "arguments", None)
        if isinstance(arguments, dict):
            calibration_args = arguments

    if not calibration_args:
        return None

    t_ref = _reference_temperature_for_arguments(calibration_args, data_root)
    repaired = repair_calibration_arguments(calibration_args, t_ref=t_ref)
    if repaired is None:
        return None

    return {
        "equation": repaired["equation"],
        "free_params": repaired["free_params"],
        "bounds": repaired["bounds"],
        "reference_temperature": repaired["reference_temperature"],
        "mode": repaired.get("mode", "single"),
    }


def _reference_temperature_for_arguments(
    arguments: dict[str, Any],
    data_root: Path,
) -> float | None:
    """The reference temperature for a centred repair: the mean of the
    observed temperature range, which is how the corpus defines it."""
    from rsrc_agent_harness import _temperature_from_observations

    resolved = dict(arguments)
    ref = resolved.get("data")
    if isinstance(ref, dict) and "$ref" in ref:
        candidate = data_root / str(ref["$ref"])
        if candidate.exists():
            resolved["data_path"] = str(candidate)
    try:
        value = _temperature_from_observations(resolved, data_root)
    except Exception:
        return None
    return value


def summarize_agent(records: list[dict[str, Any]], n_boot: int) -> dict[str, Any]:
    """Summarize multi-step agent runs: verified success, steps, failures."""
    clusters = [r.get("seed_id") or "unknown" for r in records]
    success = [1.0 if r.get("verified_success") else 0.0 for r in records]
    decisions: dict[str, int] = {}
    for record in records:
        decision = str(record.get("decision", "inconclusive"))
        decisions[decision] = decisions.get(decision, 0) + 1

    by_domain: dict[str, dict[str, int]] = {}
    for record in records:
        domain = record.get("domain") or "unknown"
        block = by_domain.setdefault(domain, {"n": 0, "accepted": 0})
        block["n"] += 1
        block["accepted"] += int(bool(record.get("verified_success")))

    action_counts: dict[str, int] = {}
    for record in records:
        for step in record.get("steps") or []:
            action = str(step.get("action"))
            action_counts[action] = action_counts.get(action, 0) + 1

    remediations: dict[str, int] = {}
    for record in records:
        for decision in record.get("system_one_decisions") or []:
            repair = decision.get("remediation")
            if repair:
                remediations[str(repair)] = remediations.get(str(repair), 0) + 1

    return {
        "n": len(records),
        "seed_clusters": len(set(clusters)),
        "verified_success": sum(success) / len(success) if success else 0.0,
        "verified_success_ci95": bootstrap_ci(success, clusters, n_boot),
        "decisions": dict(sorted(decisions.items())),
        "by_domain": by_domain,
        "mean_steps": sum(r.get("steps_taken", 0) for r in records) / len(records)
        if records
        else 0.0,
        "mean_tool_failures": sum(r.get("tool_calls_failed", 0) for r in records) / len(records)
        if records
        else 0.0,
        "parse_failures": sum(r.get("parse_failures", 0) for r in records),
        "action_overrides": sum(int(r.get("action_overrides") or 0) for r in records),
        "repairs_applied": sum(int(r.get("repairs_applied") or 0) for r in records),
        "schema_normalised": sum(
            int(r.get("schema_normalised") or 0) for r in records
        ),
        "remediations": dict(sorted(remediations.items())),
        "stopped_reasons": {
            reason: sum(1 for r in records if r.get("stopped_reason") == reason)
            for reason in sorted({str(r.get("stopped_reason")) for r in records})
        },
        "action_counts": dict(sorted(action_counts.items(), key=lambda kv: -kv[1])),
        "latency_mean_s": sum(r.get("latency_s", 0.0) for r in records) / len(records)
        if records
        else 0.0,
        "gen_tokens_mean": sum(r.get("gen_tokens", 0) for r in records) / len(records)
        if records
        else 0.0,
    }


def summarize(records: list[dict[str, Any]], n_boot: int) -> dict[str, Any]:
    rows = [{"target": r["target"], "generated": r["generated"]} for r in records]
    metrics = action_metrics(rows)
    clusters = [r.get("seed_id") or "unknown" for r in records]

    acc = [1.0 if r["action_match"] else 0.0 for r in records]
    valid = [1.0 if r["valid_json"] else 0.0 for r in records]
    args = [1.0 if r["args_exact"] else 0.0 for r in records]

    by_domain: dict[str, dict[str, int]] = {}
    for r in records:
        d = by_domain.setdefault(r.get("domain") or "unknown", {"n": 0, "action_match": 0})
        d["n"] += 1
        d["action_match"] += int(r["action_match"])

    empty_outputs = sum(1 for r in records if str(r.get("error") or "").startswith("empty_output"))
    other_errors = sum(
        1 for r in records
        if r.get("error") and not str(r["error"]).startswith("empty_output")
    )

    return {
        "n": len(records),
        "seed_clusters": len(set(clusters)),
        "valid_json": sum(valid) / len(valid),
        "action_match": sum(acc) / len(acc),
        "args_exact": sum(args) / len(args),
        "action_match_ci95": bootstrap_ci(acc, clusters, n_boot),
        "macro_f1": metrics["macro_f1"],
        "per_action": metrics["per_action"],
        "by_domain": by_domain,
        "empty_outputs": empty_outputs,
        "other_errors": other_errors,
        "latency_mean_s": sum(r["latency_s"] for r in records) / len(records),
        "gen_tokens_mean": sum(r["gen_tokens"] for r in records) / len(records),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _problem_from_item(item: dict[str, Any]) -> dict[str, Any]:
    """Rebuild the canonical problem block from a curated SFT item.

    The evaluator needs ``problem.variables`` (symbols and roles) and
    ``problem.observations_ref``. The curated item carries both, embedded in
    the user message's JSON payload.
    """
    user = next((m["content"] for m in item["messages"] if m["role"] == "user"), "")
    start = user.find("{")
    if start == -1:
        return {}
    try:
        payload, _ = json.JSONDecoder().raw_decode(user[start:])
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _observations_ref_from_item(item: dict[str, Any]) -> str | None:
    """The observation table the item refers to, if it names one.

    The path is stated in the prompt, so a model that omits it is making an
    omission rather than an unknowable choice -- and each item has exactly
    one observation table.
    """
    payload = _problem_from_item(item)
    ref = payload.get("observations_ref")
    return str(ref) if ref else None


def _run_agent_item(
    *,
    item: dict[str, Any],
    item_id: str,
    sample_idx: int,
    backend: Any,
    harness: Any,
    tokenizer: Any,
    args: Any,
) -> dict[str, Any]:
    """Run the multi-step tool loop for one item and grade the outcome."""
    from rsrc_agent_harness import (
        StepRecord,
        build_agent_prompt,
        grade_trajectory,
        parse_tool_call,
        summarize_result,
    )

    steps: list[StepRecord] = []
    sys1_decisions: list[dict[str, Any]] = []
    parse_failures = 0
    total_latency = 0.0
    gen_tokens_total = 0
    last_generation = ""
    stopped_reason = "max_steps"
    action_overrides = 0
    repairs_applied = 0
    system_one = getattr(args, "_system_one_policy", None)
    system_one_enforce = getattr(args, "system_one_enforce", False)
    sft_exec = {
        "dimensional_analysis",
        "formulation",
        "calibration",
        "rank_candidates",
        "simulation",
        "scale_audit",
        "stiffness_analysis",
    }

    for index in range(args.max_steps):
        sys1_hint: str | None = None
        sys1_action: str | None = None
        sys1_repair: dict[str, Any] | None = None
        if system_one is not None:
            from rsrc.training.system_one import state_from_agent_item

            live_state = state_from_agent_item(item, steps)
            dec = system_one.decide(live_state, sft_executable_actions=sft_exec)
            sys1_decisions.append(dec.to_dict())
            if dec.should_stop:
                stopped_reason = "system_one_stop"
                break
            if getattr(args, "system_one_guide", False) and dec.prompt_hint:
                sys1_hint = dec.prompt_hint
            if system_one_enforce:
                sys1_action = dec.action
                # When System One asks for a re-calibration, it can supply the
                # repaired parameterisation itself. The governing LLM was
                # never trained on the identifiable form (the SFT corpus
                # contains no Arrhenius family at all), so asking it to
                # repair the equation produces the same broken call again.
                # A deterministic policy can own this repair: it is 0.04 ms,
                # reproducible, and verifiable by Rosolver.
                if dec.remediation == "calibration":
                    sys1_repair = _build_calibration_repair(
                        steps, data_root=Path(args.data_root)
                    )
                    if sys1_repair is not None:
                        sys1_hint = (
                            "System One policy directive: execute 'calibration' with the "
                            "repaired, identifiable parameterisation. Use exactly: "
                            f"equation={json.dumps(sys1_repair['equation'])}, "
                            f"free_params={json.dumps(sys1_repair['free_params'])}, "
                            f"bounds={json.dumps(sys1_repair['bounds'])}. "
                            "The previous 3-parameter form was not identifiable."
                        )

        prompt = build_agent_prompt(
            item,
            steps,
            args.prompt_format,
            tokenizer,
            system_one_hint=sys1_hint,
            include_tool_schema=not getattr(args, "no_tool_schema", False),
        )
        t0 = time.time()
        try:
            generated, gen_tokens = backend.generate(
                prompt, args.max_new_tokens, args.temperature, args.seed * 100_003 + sample_idx
            )
        except Exception as exc:
            stopped_reason = f"generation_error: {type(exc).__name__}: {exc}"
            break
        total_latency += time.time() - t0
        gen_tokens_total += gen_tokens
        last_generation = generated

        call = parse_tool_call(generated)
        if call is None:
            parse_failures += 1
            stopped_reason = "unparseable_tool_call"
            break

        arguments = dict(call.arguments)
        action = call.action

        # System One owns action selection (ROADMAP 10.3: "The policy model
        # may select the next computational action"). The LLM still supplies
        # the arguments -- it is the only component that knows the equation
        # being fitted -- but it does not get to choose which tool runs.
        if sys1_action is not None and sys1_action != action:
            action_overrides += 1
            sys1_hint = (
                f"System One policy directive: execute '{sys1_action}'. "
                f"The previous generation proposed '{action}', which System One "
                f"rejected; re-issue the call as '{sys1_action}' with corrected arguments."
            )
            prompt = build_agent_prompt(
                item,
                steps,
                args.prompt_format,
                tokenizer,
                system_one_hint=sys1_hint,
                include_tool_schema=not getattr(args, "no_tool_schema", False),
            )
            t0 = time.time()
            try:
                generated, gen_tokens = backend.generate(
                    prompt,
                    args.max_new_tokens,
                    args.temperature,
                    args.seed * 100_003 + sample_idx + 7919,
                )
            except Exception as exc:
                stopped_reason = f"generation_error: {type(exc).__name__}: {exc}"
                break
            total_latency += time.time() - t0
            gen_tokens_total += gen_tokens
            last_generation = generated
            call = parse_tool_call(generated)
            if call is None:
                parse_failures += 1
                stopped_reason = "unparseable_tool_call"
                break
            arguments = dict(call.arguments)
            action = call.action
            if sys1_action != action:
                # The model still refused; execute System One's action with
                # the arguments it produced, so the trajectory stays
                # consistent with the policy's plan.
                action_overrides += 1
                arguments = dict(call.arguments)
                action = sys1_action

        # System One's deterministic repair overrides the model's arguments.
        # The model cannot produce the identifiable form (it was never trained
        # on it), so its re-calibration would repeat the same broken call.
        if sys1_repair is not None and action == "calibration":
            # Rebuild the call rather than merging into it: the model's
            # version may carry ranking-only keys (mode=rank_candidates,
            # relations, wrt) that make Rosolver rank instead of fit.
            for key in ("relations", "wrt", "criterion", "ranked"):
                arguments.pop(key, None)
            arguments.update(sys1_repair)
            repairs_applied += 1

        status, ok, error, tool, result = harness.execute(action, arguments)
        steps.append(
            StepRecord(
                index=index,
                action=action,
                arguments=arguments,
                status=status,
                ok=ok,
                error=error,
                tool=tool,
                latency_s=time.time() - t0,
                raw_generation=generated,
                parse_ok=True,
                result_summary=summarize_result(result),
                schema_normalised=bool(getattr(call, "schema_normalised", False)),
            )
        )
        if action in {"report"}:
            stopped_reason = "report"
            break

    record = {
        "item_id": item_id,
        "sample_idx": sample_idx,
        "seed_id": item.get("provenance", {}).get("seed_id"),
        "domain": item.get("provenance", {}).get("domain"),
        "difficulty": item.get("provenance", {}).get("difficulty"),
        "backend": args.backend,
        "model": args.model,
        "adapter": args.adapter,
        "prompt_format": args.prompt_format,
        "temperature": args.temperature,
        "max_new_tokens": args.max_new_tokens,
        "max_steps": args.max_steps,
        "agent_loop": True,
        "kv_cache": bool(args.kv_cache) if args.backend == "local" else None,
        "target": extract_target(item),
        "action_gold": predicted_action(extract_target(item)),
        "steps": [step.to_dict() for step in steps],
        "system_one_decisions": sys1_decisions if sys1_decisions else None,
        "system_one_enforced": bool(system_one_enforce),
        "action_overrides": action_overrides,
        "repairs_applied": repairs_applied,
        "schema_normalised": sum(
            1 for step in steps if getattr(step, "schema_normalised", False)
        ),
        "steps_taken": len(steps),
        "tool_calls_executed": len(steps),
        "tool_calls_failed": sum(1 for step in steps if not step.ok),
        "parse_failures": parse_failures,
        "stopped_reason": stopped_reason,
        "last_generation": last_generation,
        "latency_s": round(total_latency, 3),
        "gen_tokens": gen_tokens_total,
        "error": None,
    }

    # Deterministic grading against the isolated ground truth.
    experiment_id = str(item.get("provenance", {}).get("experiment_id") or "")
    if experiment_id:
        from rsrc.storage.io import read_jsonl

        raw_path = Path(args.data_root) / "raw" / "experiments.jsonl"
        experiment_record = None
        if raw_path.exists():
            for candidate in read_jsonl(raw_path):
                if str(candidate.get("experiment_id")) == experiment_id:
                    experiment_record = candidate
                    break
        if experiment_record is not None and not experiment_record.get("problem"):
            # Some raw records omit the problem block; rebuild it from the
            # curated item so the evaluator can still score the trajectory.
            experiment_record = dict(experiment_record)
            experiment_record["problem"] = _problem_from_item(item)
        if experiment_record is not None:
            from rsrc_agent_harness import calibration_grade

            evaluation = grade_trajectory(experiment_record, steps, args.data_root)
            decision = str((evaluation.get("decision") or {}).get("decision", "inconclusive"))
            # The digest carried in each step loses the calibration metrics the
            # evaluator needs; re-grade with the full result when a
            # calibration step actually ran.
            if any(step.action in {"calibration", "rank_candidates"} and step.ok for step in steps):
                detailed = calibration_grade(experiment_record, steps, args.data_root)
                if detailed.get("decision"):
                    evaluation = detailed
                    decision = str(detailed["decision"].get("decision", decision))
            record["decision"] = decision
            record["decision_reason"] = (evaluation.get("decision") or {}).get("reason")
            record["evaluation"] = evaluation
            record["verified_success"] = decision == "accepted"
        else:
            record["decision"] = "inconclusive"
            record["decision_reason"] = f"no raw record for {experiment_id}"
            record["verified_success"] = False
    else:
        record["decision"] = "inconclusive"
        record["decision_reason"] = "item has no experiment_id"
        record["verified_success"] = False
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description="Model-agnostic RSRC prompt-only benchmark")
    parser.add_argument("--backend", choices=["local", "subq"], default="local")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--adapter", type=str, default=None, help="Local backend: PEFT adapter dir")
    parser.add_argument("--split", choices=list(SPLIT_FILES), default="test")
    parser.add_argument("--data", type=str, default=None, help="Override split file path")
    parser.add_argument("--task-types", type=str, default="tool_selection")
    parser.add_argument("--seed-filter", type=str, default=None,
                        help="Only run items whose provenance.seed_id contains this "
                             "substring (e.g. 'arrhenius'). Use with --data to "
                             "re-run one section of a split.")
    parser.add_argument("--prompt-format", choices=["plain", "cue", "chat"], default="cue")
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument("--samples-per-item", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default=None,
                        help="JSONL path (default: artifacts/bench_<backend>_<split>.jsonl)")
    parser.add_argument("--summary-out", type=str, default=None)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--reasoning-effort", type=str, default=None,
                        choices=["none", "minimal", "low", "medium", "high"],
                        help="SubQ backend: reasoning effort. Reasoning tokens count "
                             "against --max-new-tokens on reasoning models.")
    parser.add_argument("--rescore", action="store_true",
                        help="Recompute scores from stored generations before summarizing")
    parser.add_argument("--kv-cache", action=argparse.BooleanOptionalAction, default=True,
                        help="Local backend: decode with a KV cache (much faster). "
                             "Use --no-kv-cache to reproduce the slow path.")
    parser.add_argument("--dry-run", action="store_true", help="Print prompts only; no model/API calls")
    parser.add_argument("--overwrite", action="store_true", help="Ignore existing JSONL results")
    parser.add_argument("--agent-loop", action="store_true",
                        help="Multi-step mode: execute each proposed tool call through "
                             "real Rosolver, feed the result back as state, and grade "
                             "the verified final answer (arms B/D).")
    parser.add_argument("--max-steps", type=int, default=6,
                        help="Maximum tool calls per item in --agent-loop mode")
    parser.add_argument("--data-root", type=str, default="data",
                        help="Dataset root for the agent loop (observations, ground truth)")
    parser.add_argument("--system-one", type=str, default=None,
                        help="Optional path to SystemOnePolicy directory/JSON (e.g. artifacts/system_one) "
                             "to govern action stopping and escalation in --agent-loop.")
    parser.add_argument("--system-one-guide", action="store_true",
                        help="Inject System One tactical directive into the System Two prompt.")
    parser.add_argument("--system-one-enforce", action="store_true",
                        help="Give System One ownership of action selection. The LLM still "
                             "supplies the arguments, but if it proposes a different tool "
                             "than System One selected, System One's choice wins (the "
                             "model is re-prompted once with the directive). This is the "
                             "division of labour in ROSOLVER_ROADMAP 10.3: 'The policy "
                             "model may select the next computational action.'")
    parser.add_argument("--no-tool-schema", action="store_true",
                        help="Do not include the Rosolver tool argument schemas in the "
                             "agent prompt. Without them an untrained model cannot know "
                             "that check_dimensions needs 'dims' -- a field the prompt "
                             "never mentions -- which makes the task partly un-answerable "
                             "rather than partly difficult. Applies to every arm equally.")
    args = parser.parse_args()

    data_path = Path(args.data) if args.data else SPLIT_FILES[args.split]
    task_types = [t.strip() for t in args.task_types.split(",") if t.strip()]
    items = load_split(data_path, task_types, args.max_items)
    if args.seed_filter:
        needle = args.seed_filter.lower()
        before = len(items)
        items = [
            item
            for item in items
            if needle in str((item.get("provenance") or {}).get("seed_id") or "").lower()
        ]
        print(f"Seed filter '{args.seed_filter}': {before} -> {len(items)} items")
    if not items:
        print(f"No items in {data_path} for {task_types}")
        return 1

    out_path = Path(args.out or f"artifacts/bench_{args.backend}_{args.split}.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path = Path(args.summary_out or out_path.with_suffix(".summary.json"))

    print(f"Data: {data_path} (split={args.split})")
    print(f"Items: {len(items)} | samples/item: {args.samples_per_item} | task_types: {task_types}")
    print(f"Backend: {args.backend} | model: {args.model} | prompt: {args.prompt_format}")
    print(f"Output: {out_path}")

    tokenizer = None
    if args.prompt_format == "chat":
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

    prompts = {}
    for item in items:
        item_id = item.get("sample_id") or hashlib.sha1(
            json.dumps(item, sort_keys=True).encode()
        ).hexdigest()[:16]
        prompts[item_id] = build_prompt(item, args.prompt_format, tokenizer)

    if args.dry_run:
        for item in items[: max(1, args.max_items or 2)]:
            item_id = item.get("sample_id")
            print(f"\n--- {item_id} ---")
            print(prompts[item_id][:400])
            print("...")
        print(f"\nDry run: {len(items)} prompts, no model or API calls made.")
        return 0

    # Resume support
    def matches_config(rec: dict[str, Any]) -> bool:
        same_mode = bool(rec.get("agent_loop")) == bool(args.agent_loop)
        if not same_mode:
            return False
        if args.agent_loop and int(rec.get("max_steps", -1)) != int(args.max_steps):
            return False
        return (
            rec.get("backend") == args.backend
            and rec.get("model") == args.model
            and rec.get("adapter") == args.adapter
            and rec.get("prompt_format") == args.prompt_format
            and float(rec.get("temperature", -1)) == float(args.temperature)
            and int(rec.get("max_new_tokens", -1)) == int(args.max_new_tokens)
            # Records made before the KV cache existed were decoded without it.
            # The cached and uncached paths produce identical token sequences
            # (verified), so they may be reused; the flag is recorded anyway.
        )

    done: set[tuple[str, int]] = set()
    if out_path.exists() and not args.overwrite:
        with open(out_path) as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if matches_config(rec) and "item_id" in rec and "sample_idx" in rec:
                    done.add((rec["item_id"], int(rec["sample_idx"])))
        if done:
            print(f"Resuming: {len(done)} (item, sample) pairs already done")

    backend: Any
    if args.backend == "local":
        import torch

        device = args.device
        if device == "auto":
            device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        if device == "mps" and not torch.backends.mps.is_available():
            print("Requested MPS but unavailable")
            return 1
        backend = LocalBackend(args.model, args.adapter, device, kv_cache=args.kv_cache)
    else:
        backend = SubQBackend(
            args.model,
            api_key=os.environ.get("SUBQ_API_KEY", ""),
            timeout=float(os.environ.get("SUBQ_TIMEOUT", "60")),
            retries=int(os.environ.get("SUBQ_RETRIES", "3")),
            reasoning_effort=args.reasoning_effort,
        )
        backend.tokenizer = tokenizer

    total = len(items) * args.samples_per_item
    processed = 0
    start = time.time()

    harness = None
    if args.agent_loop:
        from rsrc_agent_harness import AgentHarness

        harness = AgentHarness(args.data_root)
        args._system_one_policy = None
        if args.system_one:
            from rsrc.training.system_one import SystemOnePolicy

            args._system_one_policy = SystemOnePolicy.load(args.system_one)
        print(
            f"Agent loop: max_steps={args.max_steps} | data_root={args.data_root}"
            + (f" | system_one={args.system_one}" if args.system_one else "")
        )

    with open(out_path, "a") as out_f:
        for item in items:
            item_id = item.get("sample_id") or hashlib.sha1(
                json.dumps(item, sort_keys=True).encode()
            ).hexdigest()[:16]
            target_text = extract_target(item)
            for sample_idx in range(args.samples_per_item):
                if (item_id, sample_idx) in done:
                    processed += 1
                    continue

                if args.agent_loop:
                    # Bind the item's observation table so a call that omits
                    # the reference can still be executed.
                    if harness is not None:
                        harness.set_item_observations(
                            _observations_ref_from_item(item)
                        )
                    record = _run_agent_item(
                        item=item,
                        item_id=item_id,
                        sample_idx=sample_idx,
                        backend=backend,
                        harness=harness,
                        tokenizer=tokenizer,
                        args=args,
                    )
                    out_f.write(json.dumps(record) + "\n")
                    out_f.flush()
                    processed += 1
                    elapsed = time.time() - start
                    rate = processed / elapsed if elapsed else 0
                    remaining = (total - processed) / rate if rate else 0
                    print(
                        f"  {processed}/{total} | {rate:.3f}/s | eta {remaining/60:.1f} min"
                        f" | {item_id} decision={record['decision']}"
                        f" steps={record['steps_taken']}"
                        f" calls={record['tool_calls_executed']}",
                        flush=True,
                    )
                    continue

                sample_seed = args.seed * 100_003 + sample_idx
                t0 = time.time()
                try:
                    generated, gen_tokens = backend.generate(
                        prompts[item_id], args.max_new_tokens, args.temperature, sample_seed
                    )
                    error = None
                    meta = dict(getattr(backend, "last_meta", {}) or {})
                    if generated:
                        # A non-empty response that is not JSON is a real answer (prose).
                        pass
                    else:
                        # An empty response is an infrastructure/scoring problem, not
                        # a model failure. Flag it so it is not silently scored as 0.
                        status = meta.get("status")
                        incomplete = meta.get("incomplete_details")
                        usage = meta.get("usage") or {}
                        error = (
                            "empty_output"
                            f" status={status} incomplete={incomplete}"
                            f" output_tokens={usage.get('output_tokens')}"
                            f" reasoning_tokens={(usage.get('output_tokens_details') or {}).get('reasoning_tokens')}"
                        )
                except Exception as exc:  # keep the run going, record the failure
                    generated, gen_tokens, error = "", 0, f"{type(exc).__name__}: {exc}"
                    meta = dict(getattr(backend, "last_meta", {}) or {})
                latency = time.time() - t0

                s = score(generated, target_text) if generated else {
                    "valid_json": False, "action_match": False, "args_exact": False,
                }
                record = {
                    "item_id": item_id,
                    "sample_idx": sample_idx,
                    "seed_id": item.get("provenance", {}).get("seed_id"),
                    "domain": item.get("provenance", {}).get("domain"),
                    "difficulty": item.get("provenance", {}).get("difficulty"),
                    "backend": args.backend,
                    "model": args.model,
                    "adapter": args.adapter,
                    "prompt_format": args.prompt_format,
                    "temperature": args.temperature,
                    "max_new_tokens": args.max_new_tokens,
                    "kv_cache": bool(args.kv_cache) if args.backend == "local" else None,
                    "target": target_text,
                    "generated": generated,
                    "action_gold": predicted_action(target_text),
                    "action_pred": predicted_action(generated),
                    "latency_s": round(latency, 3),
                    "gen_tokens": gen_tokens,
                    "error": error,
                    "backend_meta": meta,
                    **s,
                }
                out_f.write(json.dumps(record) + "\n")
                out_f.flush()
                processed += 1

                elapsed = time.time() - start
                rate = processed / elapsed if elapsed else 0
                remaining = (total - processed) / rate if rate else 0
                print(
                    f"  {processed}/{total} | {rate:.3f}/s | eta {remaining/60:.1f} min"
                    f" | last: {item_id} gold={record['action_gold']}"
                    f" pred={record['action_pred']}"
                    f" valid={record.get('valid_json')} match={record.get('action_match')}"
                    f" | {latency:.0f}s, {gen_tokens} tok",
                    flush=True,
                )

    records = [json.loads(line) for line in open(out_path) if line.strip()]
    records = [r for r in records if matches_config(r)]
    if args.agent_loop:
        summary = summarize_agent(records, args.bootstrap)
    else:
        if args.rescore:
            for r in records:
                s = score(r.get("generated") or "", r.get("target") or "")
                r.update(s)
                r["action_gold"] = predicted_action(r.get("target") or "")
                r["action_pred"] = predicted_action(r.get("generated") or "")
        summary = summarize(records, args.bootstrap)
    try:
        data_field = str(data_path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        data_field = str(data_path)
    summary.update({
        "backend": args.backend,
        "model": args.model,
        "adapter": args.adapter,
        "prompt_format": args.prompt_format,
        "split": args.split,
        "data": data_field,
        "reasoning_effort": args.reasoning_effort,
        "decoding": {"temperature": args.temperature, "max_new_tokens": args.max_new_tokens,
                     "samples_per_item": args.samples_per_item, "seed": args.seed,
                     "kv_cache": bool(args.kv_cache) if args.backend == "local" else None},
    })
    summary_path.write_text(json.dumps(summary, indent=2))

    if args.agent_loop:
        print("\n=== Agent summary ===")
        lo, hi = summary["verified_success_ci95"]
        print(f"n={summary['n']} seed_clusters={summary['seed_clusters']}")
        print(
            f"verified_success: {summary['verified_success']:.3f}"
            f" (95% CI {lo:.3f}-{hi:.3f}, clustered)"
        )
        print(f"decisions       : {summary['decisions']}")
        print(f"mean steps      : {summary['mean_steps']:.2f}")
        print(f"mean tool fails : {summary['mean_tool_failures']:.2f}")
        print(f"parse failures  : {summary['parse_failures']}")
        print(f"stopped reasons : {summary['stopped_reasons']}")
        print(f"actions used    : {summary['action_counts']}")
        if summary.get("remediations"):
            print(f"remediations    : {summary['remediations']}")
        if summary.get("repairs_applied"):
            print(f"repairs applied : {summary['repairs_applied']}")
        if summary.get("action_overrides"):
            print(f"action overrides: {summary['action_overrides']}")
        print(
            f"mean latency    : {summary['latency_mean_s']:.2f}s"
            f" | mean gen tokens: {summary['gen_tokens_mean']:.1f}"
        )
        for domain, d in sorted(summary["by_domain"].items()):
            print(f"  {domain:20s} n={d['n']:<3d} accepted={d['accepted']}/{d['n']}")
    else:
        print("\n=== Summary ===")
        print(f"n={summary['n']} seed_clusters={summary['seed_clusters']}")
        print(f"valid_json : {summary['valid_json']:.3f}")
        lo, hi = summary["action_match_ci95"]
        print(f"action_match: {summary['action_match']:.3f} (95% CI {lo:.3f}-{hi:.3f}, clustered)")
        print(f"args_exact : {summary['args_exact']:.3f}")
        print(f"macro_f1   : {summary['macro_f1']:.3f}")
        print(f"mean latency: {summary['latency_mean_s']:.2f}s | mean gen tokens: {summary['gen_tokens_mean']:.1f}")
        if summary["empty_outputs"] or summary["other_errors"]:
            print(
                f"WARNING    : empty_outputs={summary['empty_outputs']} other_errors={summary['other_errors']}"
                " - these are not model failures; raise --max-new-tokens or inspect backend_meta"
            )
        for domain, d in sorted(summary["by_domain"].items()):
            print(f"  {domain:20s} n={d['n']:<3d} action_match={d['action_match']}/{d['n']}")
    print(f"\nRecords: {out_path}")
    print(f"Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
