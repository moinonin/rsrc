"""Shared prompt construction for RSRC SFT training and evaluation.

Training and inference must use the exact same prompt shape, otherwise the
adapter is evaluated under a distribution it never saw. Both
``train_grg_rsrc_v02.py`` and ``eval_adapter_section1.py`` import from here.

Formats:
- ``plain``: ``System: ...\\n\\nUser: ...`` (legacy, no generation cue)
- ``cue``:   same, plus ``\\n\\nAssistant:`` so an instruct model continues
             with the answer instead of writing more prose (default)
- ``chat``:  the tokenizer's chat template with ``add_generation_prompt=True``
             (evaluation only; requires a tokenizer)
"""

from __future__ import annotations

from typing import Any

ASSISTANT_CUE = "\n\nAssistant:"
DEFAULT_PROMPT_FORMAT = "cue"


def build_prompt_text(
    item: dict[str, Any],
    prompt_format: str = DEFAULT_PROMPT_FORMAT,
    include_system: bool = True,
) -> str:
    """Build a plain-text prompt from an SFT item's system/user messages."""
    if prompt_format not in ("plain", "cue"):
        raise ValueError(f"Unsupported text prompt format: {prompt_format}")

    parts: list[str] = []
    for msg in item["messages"]:
        if msg["role"] == "system" and include_system:
            parts.append(f"System: {msg['content']}")
        elif msg["role"] == "user":
            parts.append(f"User: {msg['content']}")
    prompt = "\n\n".join(parts)
    if prompt_format == "cue":
        prompt += ASSISTANT_CUE
    return prompt


def build_chat_prompt(tokenizer, item: dict[str, Any]) -> str:
    """Build a chat-templated prompt with a generation prompt appended."""
    messages = [
        {"role": msg["role"], "content": msg["content"]}
        for msg in item["messages"]
        if msg["role"] in ("system", "user")
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
