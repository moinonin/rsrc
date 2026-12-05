"""Ollama Cloud client.

Calls hosted open models through https://ollama.com using the official
``ollama`` Python package. The API key is read from ``OLLAMA_API_KEY`` (loaded
from the project's ``.env`` when present) and passed explicitly in the
``Authorization`` header. This module is server/CLI code only; never import it
from browser code.
"""

from __future__ import annotations

import os

import ollama

from rsrc.llm.env import load_env_file

DEFAULT_HOST = "https://ollama.com"
DEFAULT_MODEL = "glm-5.3-flash"
DEFAULT_TIMEOUT_SECONDS = 120.0


class OllamaConfigError(RuntimeError):
    """Raised when Ollama is not configured (missing API key)."""


class OllamaRequestError(RuntimeError):
    """Raised when a request to Ollama fails."""


def api_key() -> str:
    """Return the configured API key without ever logging its value."""
    load_env_file()
    key = os.environ.get("OLLAMA_API_KEY", "").strip()
    if not key:
        raise OllamaConfigError(
            "OLLAMA_API_KEY is not set. Add it to the project .env file "
            "(OLLAMA_API_KEY=...) or export it in your shell."
        )
    return key


def build_client(timeout: float = DEFAULT_TIMEOUT_SECONDS) -> ollama.Client:
    """Create a client for Ollama Cloud with an explicit bearer token."""
    key = api_key()
    return ollama.Client(
        host=DEFAULT_HOST,
        headers={"Authorization": f"Bearer {key}"},
        timeout=timeout,
    )


def chat(
    prompt: str,
    *,
    model: str = DEFAULT_MODEL,
    system: str | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> str:
    """Send one chat request to Ollama Cloud and return the reply text."""
    if not prompt or not prompt.strip():
        raise OllamaRequestError("prompt must not be empty")

    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    client = build_client(timeout=timeout)
    try:
        response = client.chat(model=model, messages=messages, stream=False)
    except ollama.ResponseError as exc:
        raise OllamaRequestError(_describe_response_error(exc, model)) from exc
    except Exception as exc:  # network, DNS, timeout, protocol errors
        raise OllamaRequestError(
            f"Could not reach Ollama at {DEFAULT_HOST}: {type(exc).__name__}: {exc}"
        ) from exc

    content = getattr(getattr(response, "message", None), "content", None)
    if not content:
        raise OllamaRequestError("Ollama returned an empty response")
    return str(content)


def _describe_response_error(exc: ollama.ResponseError, model: str) -> str:
    status = getattr(exc, "status_code", None)
    detail = getattr(exc, "error", None) or str(exc)
    if status == 401:
        return "Ollama rejected the request (401). OLLAMA_API_KEY is wrong or missing."
    if status == 402:
        return "Ollama reported insufficient usage credits (402). Add credits before retrying."
    if status == 404:
        return f"Model {model!r} was not found (404). Check the model name at https://ollama.com/api/tags."
    if status == 429:
        return "Ollama usage limit reached (429). Wait for the limit to reset or check your plan."
    if status is not None:
        return f"Ollama request failed ({status}): {detail}"
    return f"Ollama request failed: {detail}"
