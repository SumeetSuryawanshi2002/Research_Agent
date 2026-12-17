"""
Local / open-weight model support for the vendored AI-Scientist-v2 code.

Any OpenAI-compatible server works: vLLM, Ollama (``/v1``), llama.cpp server, SGLang,
LiteLLM proxy. Configuration comes from environment variables that freephdlabor's
launcher exports from the active LLM profile:

    RUN_EXPERIMENT_API_BASE   e.g. http://127.0.0.1:11434/v1  or  http://gpu-box:8000/v1
    RUN_EXPERIMENT_API_KEY    usually "EMPTY" for local servers
    RUN_EXPERIMENT_PROVIDER   ollama | vllm | openai_compatible
    RUN_EXPERIMENT_TIMEOUT    seconds per request (default 1800; the openai client's own default is 600)
    RUN_EXPERIMENT_THINK      "0" turns hybrid reasoning off on Ollama (its /v1 API thinks unless told not to)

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
DEFAULT_TIMEOUT = 1800.0


def request_timeout() -> float:
    """Seconds per request. At ~5 tok/s the openai client's 600 s default aborts and re-sends long answers."""
    try:
        value = float(os.environ.get("RUN_EXPERIMENT_TIMEOUT") or DEFAULT_TIMEOUT)
    except ValueError:
        return DEFAULT_TIMEOUT
    return value if value > 0 else DEFAULT_TIMEOUT


def thinking_kwargs() -> dict[str, Any]:
    """Request arguments that switch hybrid reasoning off, when the profile asks for it.

    Ollama enables thinking by default on every model that supports it, so without this qwen3:32b spent minutes
    reasoning before each small verdict even though the profile says ``think: false``.
    """
    if os.environ.get("RUN_EXPERIMENT_PROVIDER", "").lower() == "ollama" and os.environ.get("RUN_EXPERIMENT_THINK") == "0":
        return {"reasoning_effort": "none"}
    return {}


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
    return openai.OpenAI(
        api_key=api_key(),
        base_url=base,
        max_retries=max_retries,
        timeout=timeout if timeout is not None else request_timeout(),
    )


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
    extra = {**thinking_kwargs(), **extra}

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
