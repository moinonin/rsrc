"""Model-provider integrations for RSRC."""

from rsrc.llm.ollama_client import (
    DEFAULT_HOST,
    DEFAULT_MODEL,
    OllamaConfigError,
    OllamaRequestError,
    api_key,
    build_client,
    chat,
)

__all__ = [
    "DEFAULT_HOST",
    "DEFAULT_MODEL",
    "OllamaConfigError",
    "OllamaRequestError",
    "api_key",
    "build_client",
    "chat",
]
