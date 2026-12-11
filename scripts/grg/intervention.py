"""InterventionSampler — production LLM sampler with GRG-guided intervention.

Implements the best-tested intervention from the AGSM collapse-horizon study:

    n-gram (trigram) blocking  +  vel_trigger sampling  +  velocity-based recovery

Two tiers:
    "full"  — n-gram + vel_trigger + collapse-and-recover (best min_horizon, higher latency)
    "fast"  — n-gram + vel_trigger, no recovery (degen 0.00 / qual 1.000, lower latency)

Settled parameters (see examples/llms/INTERVENTIONS.md):
    n = 3,  v_panic = -0.02,  v_trigger = -0.01,  stable guard |v| < 0.005 & alpha > floor,
    vel action: top_k=20, temp=1.2, noise=0.1,  max_rec = 5.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from grg.early_warning import EarlyWarningSystem
from grg.metrics import AlphaMomentumTracker

BackendFn = Callable[[str], "CandidateBatch"]


@dataclass
class CandidateBatch:
    """Top-k candidates returned by a backend for the next token."""

    tokens: list[str]
    logprobs: list[float]


@dataclass
class InterventionConfig:
    """Configuration for an InterventionSampler."""

    model: str = "qwen2.5-coder:7b-instruct"
    ollama_url: str = "http://localhost:11434/api/generate"
    max_tokens: int = 256
    tier: str = "full"  # "full" | "fast"
    ngram_n: int = 8
    top_logprobs: int = 20
    floor: float = 0.10
    v_panic: float = -0.02
    v_trigger: float = -0.01
    ewi_threshold: float = 0.50
    stable_guard: float = 0.005
    vel_top_k: int = 5
    vel_temp: float = 0.2
    vel_noise: float = 0.0
    base_temp: float = 0.4
    max_rec: int = 5
    stop_tokens: tuple[str, ...] = ("<|im_end|>", "<|endoftext|>", "<|eot_id|>")
    grammar_constraint: bool = False
    grammar_reject_fillers: bool = True
    seed: int = 0

    def __post_init__(self) -> None:
        if self.tier not in ("full", "fast"):
            raise ValueError(f"tier must be 'full' or 'fast', got {self.tier!r}")
        if self.ngram_n < 2:
            raise ValueError("ngram_n must be >= 2")
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        if self.top_logprobs < 1:
            raise ValueError("top_logprobs must be >= 1")
        if self.max_rec < 0:
            raise ValueError("max_rec must be >= 0")


@dataclass
class TokenTelemetry:
    step: int
    token: str
    logprob: float
    abs_logprob: float
    alpha: float
    v_alpha: float
    m_alpha: float
    horizon: float
    is_collapsing: bool
    is_stable: bool
    intervened: bool


@dataclass
class GenerationResult:
    text: str
    tokens: list[str] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)
    min_horizon: float = float("inf")
    mean_horizon: float = 0.0
    quality: float = 1.0
    degenerated: bool = False
    collapse_onset: int | None = None
    n_interventions: int = 0
    n_masked: int = 0
    n_recoveries: int = 0
    token_stats: list[TokenTelemetry] = field(default_factory=list)


def _distinct_n(tokens: list[str], n: int) -> float:
    if len(tokens) < n:
        return 1.0
    grams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    return len(set(grams)) / max(len(grams), 1)


# Known filler tokens that are not valid Python code tokens
_FILLER_TOKENS = {
    "Certainly", "Sure", "Here", "I", "The", "This", "Let", "We", "You",
    "```", "``", "Here's", "Here is",
}

def _is_python_token(tok: str) -> bool:
    """Heuristic: is tok a plausible Python code token (not filler/garbage)?"""
    s = tok.strip()
    if s == "":
        return True
    if s in _FILLER_TOKENS:
        return False
    # reject tokens that are clearly prose (contain letters but no code structure)
    # allow identifiers, keywords, operators, punctuation, numbers, whitespace
    import re as _re
    # A token is ok if it's mostly code-like: whitespace, identifiers, digits, operators, punctuation
    if _re.fullmatch(r"[\s\w+\-*/%=<>()\[\]{},.:!&|^~@#\"'\\]+", s):
        # but reject if it's a known filler word
        if s.strip().isalpha() and len(s.strip()) > 2 and s.strip().lower() not in {
            "if", "for", "def", "in", "and", "or", "not", "is", "return", "else",
            "elif", "while", "try", "except", "with", "as", "pass", "break",
            "continue", "import", "from", "class", "lambda", "yield", "raise",
            "true", "false", "none", "range", "len", "int", "str", "list",
            "print", "abs", "min", "max", "sum", "zip", "map", "filter",
        }:
            # could be a variable name (ok) or a filler word (not ok)
            # heuristic: if capitalized and not a class name context, reject
            if s.strip()[0].isupper():
                return False
        return True
    return False


def _bracket_delta(tok: str) -> int:
    """Net bracket balance change from a token."""
    d = 0
    for ch in tok:
        if ch in "([{":
            d += 1
        elif ch in ")]}":
            d -= 1
    return d


def _could_be_valid_prefix(code: str) -> bool:
    """Check if code could be extended to valid Python (no hard syntax errors)."""
    import ast
    try:
        ast.parse(code)
        return True
    except SyntaxError as e:
        # "unexpected EOF while parsing" means incomplete but not broken
        msg = str(e).lower()
        if "unexpected eof" in msg or "expected an indented block" in msg:
            return True
        # other syntax errors mean broken
        return False
    except Exception:
        return True

def _ngram_blocked(generated: list[str], tok: str, n: int) -> bool:
    if len(generated) + 1 < n:
        return False
    cand = generated + [tok]
    gram = tuple(cand[-n:])
    seen = {tuple(generated[i : i + n]) for i in range(len(generated) - n + 1)}
    return gram in seen


class InterventionSampler:
    """Sampler wrapping a backend with the best-tested GRG intervention.

    Parameters
    ----------
    config : InterventionConfig
        Tuning parameters (tier, thresholds, ...).
    backend : callable, optional
        A function ``backend(prompt) -> CandidateBatch`` returning top-k
        candidates for the next token. Defaults to an Ollama HTTP backend
        built from ``config``. Inject a fake backend for testing.
    """

    def __init__(
        self,
        config: InterventionConfig | None = None,
        backend: BackendFn | None = None,
    ) -> None:
        self.config = config or InterventionConfig()
        self.backend = backend or self._make_ollama_backend(self.config)
        self._validate_config()

    def _validate_config(self) -> None:
        c = self.config
        if c.tier not in ("full", "fast"):
            raise ValueError(f"tier must be 'full' or 'fast', got {c.tier!r}")
        if c.ngram_n < 2:
            raise ValueError("ngram_n must be >= 2")
        if c.max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")

    @staticmethod
    def _make_ollama_backend(config: InterventionConfig) -> BackendFn:
        import requests

        def backend(prompt: str) -> CandidateBatch:
            payload = {
                "model": config.model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "num_predict": 1,
                    "temperature": 1.0,
                    "top_p": 1.0,
                },
                "logprobs": True,
                "top_logprobs": config.top_logprobs,
            }
            r = requests.post(config.ollama_url, json=payload, timeout=120)
            r.raise_for_status()
            d = r.json()
            entry = d["logprobs"][0]
            top = entry.get("top_logprobs", [])
            tokens = [e["token"] for e in top]
            lps = [float(e["logprob"]) for e in top]
            return CandidateBatch(tokens=tokens, logprobs=lps)

        return backend

    @property
    def do_recovery(self) -> bool:
        return self.config.tier == "full"

    def generate(
        self,
        prompt: str,
        seed: int | None = None,
        max_tokens: int | None = None,
    ) -> GenerationResult:
        """Generate up to ``max_tokens`` tokens from ``prompt``.

        Returns a ``GenerationResult`` with text, tokens, logprobs and GRG
        telemetry (min_horizon, per-token stats, intervention counts, ...).
        """
        c = self.config
        if seed is None:
            seed = c.seed
        if max_tokens is None:
            max_tokens = c.max_tokens
        random.seed(seed)
        np.random.seed(seed)

        def _make_ews() -> EarlyWarningSystem:
            return EarlyWarningSystem(
                window_size=20,
                alpha_ema=0.3,
                k=5,
                mu=3.0,
                nu=1.0,
                lambda_=0.1,
                safety_floor=c.floor,
                panic_threshold=c.v_panic,
                threshold=c.ewi_threshold,
            )

        ews = _make_ews()
        last_ewi_warn = False
        toks: list[str] = []
        lps: list[float] = []
        stats_seq: list[TokenTelemetry] = []
        n_masked_total = 0
        n_int = 0
        n_rec = 0
        last_stable = -1
        current_text = prompt

        # Extract code prefix from prompt (for grammar constraint)
        if "黑assistant\n" in prompt:
            code_prefix = prompt.split("黑assistant\n")[-1]
        else:
            code_prefix = prompt

        while len(toks) < max_tokens:
            batch = self.backend(current_text)
            if not batch.tokens:
                break
            toks_top = list(batch.tokens)
            lps_top = np.asarray(batch.logprobs, dtype=float)
            if lps_top.size == 0:
                break
            natural_probs = np.exp(lps_top)
            s = natural_probs.sum()
            if s <= 0:
                break
            natural_probs = natural_probs / s

            st = ews.tracker.get_stats(v_panic=c.v_panic, floor=c.floor)
            v_alpha = float(st["v_alpha"])
            is_stable = bool(st["is_stable"])
            intervene = len(toks) >= 4 and (last_ewi_warn or (v_alpha < c.v_trigger and not is_stable))
            if intervene:
                n_int += 1
            temp = c.vel_temp if intervene else c.base_temp
            top_k = c.vel_top_k if intervene else 0
            noise = c.vel_noise if intervene else 0.0

            adjusted_logits = lps_top / temp
            if noise > 0:
                adjusted_logits = adjusted_logits + np.random.randn(len(adjusted_logits)) * noise
            adjusted_probs = np.exp(adjusted_logits - adjusted_logits.max())
            if top_k > 0 and top_k < len(adjusted_probs):
                idx = np.argsort(adjusted_probs)[::-1][:top_k]
                mask = np.zeros_like(adjusted_probs)
                mask[idx] = 1.0
                adjusted_probs = adjusted_probs * mask
            s = adjusted_probs.sum()
            adjusted_probs = natural_probs.copy() if s <= 0 else adjusted_probs / s

            # n-gram blocking
            mask = np.ones(len(toks_top))
            n_masked = 0
            for j, tokc in enumerate(toks_top):
                if _ngram_blocked(toks, tokc, c.ngram_n):
                    mask[j] = 0.0
                    n_masked += 1
            adjusted_probs = adjusted_probs * mask
            s = adjusted_probs.sum()
            adjusted_probs = natural_probs.copy() if s <= 0 else adjusted_probs / s
            n_masked_total += n_masked

            # grammar constraint: mask tokens that break Python syntax or are filler
            if c.grammar_constraint:
                gmask = np.ones(len(toks_top))
                generated_code = "".join(toks)
                bracket_balance = 0
                for t in toks:
                    bracket_balance += _bracket_delta(t)
                for j, tokc in enumerate(toks_top):
                    if c.grammar_reject_fillers and not _is_python_token(tokc):
                        gmask[j] = 0.0
                        continue
                    new_bal = bracket_balance + _bracket_delta(tokc)
                    if new_bal < 0:
                        gmask[j] = 0.0
                        continue
                    candidate_code = code_prefix + generated_code + tokc
                    if not _could_be_valid_prefix(candidate_code):
                        gmask[j] = 0.0
                        continue
                adjusted_probs = adjusted_probs * gmask
                s = adjusted_probs.sum()
                adjusted_probs = natural_probs.copy() if s <= 0 else adjusted_probs / s

            chosen_idx = int(np.random.choice(len(adjusted_probs), p=adjusted_probs))
            chosen_token = toks_top[chosen_idx]
            chosen_logprob = float(lps_top[chosen_idx])

            if c.stop_tokens and any(st_tok in chosen_token for st_tok in c.stop_tokens):
                break

            # Health = token certainty exp(logprob) in (0, 1]; high = confident, low = collapsing
            certainty = float(np.exp(min(0.0, chosen_logprob)))
            ewi_reading = ews.push(certainty)
            last_ewi_warn = bool(ewi_reading.warning)
            st2 = ews.tracker.get_stats(v_panic=c.v_panic, floor=c.floor)

            # recovery (full tier only)
            should_recover = (
                self.do_recovery
                and bool(st2["is_collapsing"])
                and len(toks) >= 4
                and n_rec < c.max_rec
                and last_stable >= 0
            )
            if should_recover:
                keep = last_stable + 1
                toks = toks[:keep]
                lps = lps[:keep]
                stats_seq = stats_seq[:keep]
                ews = _make_ews()
                for lp in lps:
                    ews.push(float(np.exp(min(0.0, lp))))
                last_ewi_warn = False
                current_text = prompt + "".join(toks)
                n_rec += 1
                last_stable = len(toks) - 1 if toks else -1
                continue

            toks.append(chosen_token)
            lps.append(chosen_logprob)
            telem = TokenTelemetry(
                step=len(toks) - 1,
                token=chosen_token,
                logprob=chosen_logprob,
                abs_logprob=float(abs(chosen_logprob)),
                alpha=float(st2["alpha"]),
                v_alpha=float(st2["v_alpha"]),
                m_alpha=float(st2["m_alpha"]),
                horizon=float(min(st2["horizon"], 999.0)),
                is_collapsing=bool(st2["is_collapsing"]),
                is_stable=bool(st2["is_stable"]),
                intervened=bool(intervene),
            )
            stats_seq.append(telem)
            if st2["is_stable"]:
                last_stable = len(toks) - 1
            current_text += chosen_token

        # recompute min_horizon from certainty trajectory
        tr = AlphaMomentumTracker()
        hs: list[float] = []
        for lp in lps:
            tr.push(float(np.exp(min(0.0, float(lp)))))
            hs.append(tr.get_stats(floor=c.floor)["horizon"])
        minh = min(hs) if hs else 999.0
        onset = next((i for i, s in enumerate(stats_seq) if s.is_collapsing), None)

        result = GenerationResult(
            text=prompt + "".join(toks),
            tokens=list(toks),
            logprobs=list(lps),
            min_horizon=float(min(minh, 999.0)),
            mean_horizon=float(np.mean([s.horizon for s in stats_seq])) if stats_seq else 0.0,
            quality=float(_distinct_n(toks, 3)),
            degenerated=bool(minh <= 5),
            collapse_onset=onset,
            n_interventions=n_int,
            n_masked=n_masked_total,
            n_recoveries=n_rec,
            token_stats=stats_seq,
        )
        return result
