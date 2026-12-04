"""
Local / open-weight model support for the vendored AI-Scientist-v2 code.

Any OpenAI-compatible server works: vLLM, Ollama (``/v1``), llama.cpp server, SGLang,
LiteLLM proxy. Configuration comes from environment variables that freephdlabor's
launcher exports from the active LLM profile:

    RUN_EXPERIMENT_API_BASE   e.g. http://127.0.0.1:11434/v1  or  http://gpu-box:8000/v1
    RUN_EXPERIMENT_API_KEY    usually "EMPTY" for local servers
    RUN_EXPERIMENT_PROVIDER   ollama | vllm | openai_compatible (informational)

A model is treated as *local* when RUN_EXPERIMENT_API_BASE is set and the model name does
not look like a proprietary hosted model, or when the name carries an explicit ``local/``
prefix (which is stripped before the request).
"""

from __future__ import annotations

import os
from typing import Any, Iterable

import openai

LOCAL_PREFIX = "local/"
_PROPRIETARY_MARKERS = ("gpt-", "claude", "gemini", "grok", "o1-", "o3-", "o4-", "bedrock/", "vertex_ai/")

MAX_NUM_TOKENS = int(os.environ.get("RUN_EXPERIMENT_MAX_TOKENS", "4096"))


def api_base() -> str | None:
    base = os.environ.get("RUN_EXPERIMENT_API_BASE")
    return base.rstrip("/") if base else None


def api_key() -> str:
    return os.environ.get("RUN_EXPERIMENT_API_KEY", "EMPTY") or "EMPTY"


def looks_proprietary(model: str) -> bool:
    lowered = model.lower()
    return any(marker in lowered for marker in _PROPRIETARY_MARKERS)


def is_local_model(model: str) -> bool:
    if not model:
        return False
    if model.startswith(LOCAL_PREFIX):
        return True
    return api_base() is not None and not looks_proprietary(model)


def strip_local_prefix(model: str) -> str:
    return model[len(LOCAL_PREFIX):] if model.startswith(LOCAL_PREFIX) else model


def local_client(max_retries: int = 2, timeout: float | None = None) -> openai.OpenAI:
    base = api_base()
    if base is None:
        raise RuntimeError(
            "RUN_EXPERIMENT_API_BASE is not set; cannot build a local OpenAI-compatible client."
        )
    kwargs: dict[str, Any] = {"api_key": api_key(), "base_url": base, "max_retries": max_retries}
    if timeout is not None:
        kwargs["timeout"] = timeout
    return openai.OpenAI(**kwargs)


def is_local_client(client: Any) -> bool:
    """True when ``client`` is an OpenAI client pointed at RUN_EXPERIMENT_API_BASE."""
    base = api_base()
    try:
        return base is not None and str(client.base_url).rstrip("/") == base
    except AttributeError:
        return False


def chat(
    client: openai.OpenAI,
    model: str,
    system_message: str | None,
    messages: Iterable[dict[str, Any]],
    temperature: float = 0.7,
    max_tokens: int | None = None,
    n: int = 1,
    **extra: Any,
) -> list[str]:
    """Plain chat completion against a local server. Returns ``n`` contents.

    ``n`` is emulated with sequential calls because several local servers ignore it.
    """
    full_messages: list[dict[str, Any]] = []
    if system_message:
        full_messages.append({"role": "system", "content": system_message})
    full_messages.extend(messages)

    outputs: list[str] = []
    for _ in range(max(1, n)):
        response = client.chat.completions.create(
            model=strip_local_prefix(model),
            messages=full_messages,
            temperature=temperature,
            max_tokens=max_tokens or MAX_NUM_TOKENS,
            **extra,
        )
        outputs.append(response.choices[0].message.content or "")
    return outputs
