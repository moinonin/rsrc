"""Minimal OpenAI-compatible chat client (dependency-free).

Talks to any ``/v1/chat/completions`` endpoint — NVIDIA's hosted catalogue
(``https://integrate.api.nvidia.com/v1``) and Gemini's OpenAI layer
(``https://generativelanguage.googleapis.com/v1beta/openai``) both speak this
protocol. The API key is read from the provider-specific variable in the
project ``.env`` (``NVIDIA_API_KEY``, ``GEMINI_API_KEY``/``GOOGLE_API_KEY``)
or the environment, and is never logged.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

from rsrc.llm.env import load_env_file

PROVIDER_BASE_URLS = {
    "nvidia": "https://integrate.api.nvidia.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    # Local Ollama daemon (no key required). http is allowed only for
    # loopback hosts — enforced in chat().
    "ollama_local": "http://localhost:11434/v1",
}
PROVIDER_KEY_VARS = {
    "nvidia": ("NVIDIA_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "ollama_local": (),  # local daemon needs no key
}
DEFAULT_TIMEOUT_SECONDS = 120.0


class OpenAICompatConfigError(RuntimeError):
    """Raised when the provider is not configured (missing API key)."""


class OpenAICompatRequestError(RuntimeError):
    """Raised when a request to the provider fails."""


def api_key(provider: str) -> str:
    """Return the configured key for a provider without ever logging its value.

    Providers with no key requirement (the local Ollama daemon) return "".
    """
    load_env_file()
    for var in PROVIDER_KEY_VARS.get(provider, ()):
        key = os.environ.get(var, "").strip()
        if key:
            return key
    if not PROVIDER_KEY_VARS.get(provider, ()):
        return ""
    raise OpenAICompatConfigError(
        f"No API key for provider {provider!r}. Set one of "
        f"{PROVIDER_KEY_VARS.get(provider, ())} in the project .env or your shell."
    )


def chat(
    prompt: str,
    *,
    model: str,
    provider: str = "nvidia",
    system: str | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    base_url: str | None = None,
    temperature: float = 0.0,
    retries: int = 0,
    backoff_s: float = 20.0,
) -> str:
    """Send one chat completion request and return the reply text.

    Transient provider failures (429 rate limit, 503 high demand) are retried
    with a fixed backoff up to ``retries`` times; every other error raises.
    """
    if not prompt or not prompt.strip():
        raise OpenAICompatRequestError("prompt must not be empty")
    key = api_key(provider)
    url = (base_url or PROVIDER_BASE_URLS.get(provider, "")).rstrip("/") + "/chat/completions"
    if not url.startswith("https://"):
        # Plain http is only permitted for loopback endpoints (local Ollama).
        host = urllib.parse.urlsplit(url).hostname or ""
        if host not in {"localhost", "127.0.0.1", "::1"}:
            raise OpenAICompatRequestError(f"refusing non-https remote endpoint: {url!r}")

    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    payload = json.dumps(
        {"model": model, "messages": messages, "temperature": temperature, "stream": False}
    ).encode()
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    transient_status: int | None = None
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = json.loads(response.read().decode())
            break
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode()[:400]
            except Exception:  # body already consumed or unreadable
                detail = ""
            if exc.code in {429, 503} and attempt < retries:
                transient_status = exc.code
                time.sleep(backoff_s)
                continue
            raise OpenAICompatRequestError(
                _describe_http_error(exc.code, model, detail)
            ) from exc
        except Exception as exc:  # network, DNS, timeout, protocol errors
            raise OpenAICompatRequestError(
                f"Could not reach {url}: {type(exc).__name__}: {exc}"
            ) from exc
    else:  # exhausted retries on a transient status
        raise OpenAICompatRequestError(
            _describe_http_error(transient_status or 503, model, "retries exhausted")
        )

    try:
        content = body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise OpenAICompatRequestError(
            f"Unexpected response shape from {provider}: {json.dumps(body)[:300]}"
        ) from exc
    if not content:
        raise OpenAICompatRequestError(f"{provider} returned an empty response")
    return str(content)


def list_models(provider: str = "nvidia", timeout: float = 30.0) -> list[str]:
    """List model ids available to the configured provider key."""
    key = api_key(provider)
    url = (PROVIDER_BASE_URLS.get(provider, "")).rstrip("/") + "/models"
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.loads(response.read().decode())
    return sorted(entry.get("id", "") for entry in body.get("data", []))


def _describe_http_error(status: int, model: str, detail: str) -> str:
    if status == 401:
        return f"{model!r}: unauthorized (401). The provider API key is wrong or missing."
    if status == 402:
        return f"{model!r}: insufficient credits (402). Top up the provider account."
    if status == 403:
        return f"{model!r}: forbidden (403). The key may lack access to this model."
    if status == 404:
        return f"{model!r}: model or endpoint not found (404). Check the model id."
    if status == 429:
        return f"{model!r}: rate limited (429). Retry later."
    return f"{model!r}: request failed ({status}): {detail}"
