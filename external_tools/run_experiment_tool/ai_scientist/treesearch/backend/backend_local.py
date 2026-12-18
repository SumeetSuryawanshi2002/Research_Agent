"""
OpenAI-compatible backend for locally served open-weight models (vLLM, Ollama, llama.cpp,
SGLang). Mirrors ``backend_openai.query`` but:

* points the client at RUN_EXPERIMENT_API_BASE,
* emulates forced function calling when the server returns no tool call, by asking for
  JSON that matches the function's parameter schema (``response_format`` JSON mode) and
  validating it with jsonschema,
* never sends ``seed`` or ``n`` (ignored or rejected by some servers),
* sends a system-only prompt as a user message (see ``_messages``),
* keeps one HTTP client per process (see ``_setup_client``).
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any

import jsonschema
import openai
from funcy import notnone, select_values

from .utils import FunctionSpec, OutputType, backoff_create, opt_messages_to_list

logger = logging.getLogger("ai-scientist")

_client: openai.OpenAI | None = None
_client_pid: int | None = None

# Used when the caller sets no limit. Generous for one experiment script, but finite: an unbounded answer on a
# ~5 tok/s server would otherwise run into the request timeout and be generated again from scratch.
DEFAULT_MAX_TOKENS = int(os.environ.get("RUN_EXPERIMENT_MAX_OUTPUT_TOKENS", "8192"))

LOCAL_TIMEOUT_EXCEPTIONS = (
    openai.RateLimitError,
    openai.APIConnectionError,
    openai.APITimeoutError,
    openai.InternalServerError,
)

_JSON_BLOCK = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def _setup_client() -> None:
    """Create the client on first use in each process.

    The tree search makes a call in the parent and then forks its workers. A client created before the fork is
    inherited together with its open keep-alive socket, so two workers wrote their requests into the same TCP
    connection: Ollama parsed one worker's "POST ..." as the other's JSON body (HTTP 400 "invalid character 'P'
    looking for beginning of value"), and responses were cut short or crossed.
    """
    global _client, _client_pid
    if _client is not None and _client_pid == os.getpid():
        return
    from ai_scientist.local_models import local_client

    _client = local_client(max_retries=0)
    _client_pid = os.getpid()


def _messages(system_message: str | None, user_message: str | None) -> list[dict[str, Any]]:
    """Chat messages, with a system-only prompt sent as the user turn.

    The runner passes nearly every prompt as ``system_message`` alone. Ollama's qwen3-coder renderer opens the
    assistant turn only after a non-system message, so the model received an unfinished conversation and answered
    with fragments such as ".org" or nothing at all. Other chat templates reject a conversation with no user turn.
    """
    if system_message and not user_message:
        return opt_messages_to_list(None, system_message)
    return opt_messages_to_list(system_message, user_message)


def _create(**kwargs: Any) -> Any:
    """One chat completion with backoff; drops ``reasoning_effort`` for servers that do not accept it."""
    try:
        return backoff_create(_client.chat.completions.create, LOCAL_TIMEOUT_EXCEPTIONS, **kwargs)
    except openai.BadRequestError as exc:
        if "reasoning_effort" in kwargs and re.search(r"reason|think", str(exc), re.IGNORECASE):
            kwargs.pop("reasoning_effort")
            return backoff_create(_client.chat.completions.create, LOCAL_TIMEOUT_EXCEPTIONS, **kwargs)
        raise


def _extract_json(text: str) -> dict | None:
    if not text:
        return None
    candidates = _JSON_BLOCK.findall(text)
    if not candidates:
        # greedy outermost braces
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            candidates = [text[start : end + 1]]
    for cand in candidates:
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            try:
                return json.loads(re.sub(r"[\x00-\x1F\x7F]", "", cand))
            except json.JSONDecodeError:
                continue
    return None


def _json_fallback(messages: list[dict[str, Any]], func_spec: FunctionSpec, filtered_kwargs: dict) -> dict:
    """Ask for a JSON object matching the function schema; validate; retry once on failure."""
    schema = func_spec.json_schema
    instruction = (
        f"\n\nRespond ONLY with a JSON object (no prose, no markdown fences) that is valid for the "
        f"function `{func_spec.name}` ({func_spec.description}). The JSON must satisfy this schema:\n"
        f"{json.dumps(schema)}"
    )
    fallback_messages = [dict(m) for m in messages]
    content = fallback_messages[-1].get("content") or ""
    if isinstance(content, list):
        # A message with images is a list of parts. Adding a string to it raised TypeError, so every plot analysis
        # that needed this fallback failed and its node was dropped from the working attempts.
        content = list(content) + [{"type": "text", "text": instruction}]
    else:
        content = content + instruction
    fallback_messages[-1] = {"role": fallback_messages[-1]["role"], "content": content}
    kwargs = {k: v for k, v in filtered_kwargs.items() if k not in ("tools", "tool_choice")}
    last_error: Exception | None = None
    for attempt in range(2):
        try:
            completion = _create(
                messages=fallback_messages,
                response_format={"type": "json_object"},
                **kwargs,
            )
            parsed = _extract_json(completion.choices[0].message.content or "")
            if parsed is None:
                raise ValueError("no JSON object in response")
            jsonschema.validate(parsed, schema)
            return parsed
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            logger.warning(f"local JSON fallback attempt {attempt + 1} failed: {exc}")
            fallback_messages.append({"role": "user", "content": f"Invalid: {exc}. Return only the corrected JSON object."})
    raise RuntimeError(f"Local model could not produce schema-valid JSON for {func_spec.name}: {last_error}")


def query(
    system_message: str | None,
    user_message: str | None,
    func_spec: FunctionSpec | None = None,
    **model_kwargs,
) -> tuple[OutputType, float, int, int, dict]:
    _setup_client()
    from ai_scientist.local_models import strip_local_prefix, thinking_kwargs

    filtered_kwargs: dict = select_values(notnone, model_kwargs)  # type: ignore[arg-type]
    filtered_kwargs.pop("seed", None)
    filtered_kwargs.pop("n", None)
    filtered_kwargs.pop("reasoning_effort", None)
    if "model" in filtered_kwargs:
        filtered_kwargs["model"] = strip_local_prefix(filtered_kwargs["model"])
    filtered_kwargs.setdefault("max_tokens", DEFAULT_MAX_TOKENS)
    filtered_kwargs.update(thinking_kwargs())

    messages = _messages(system_message, user_message)

    t0 = time.time()
    if func_spec is None:
        completion = _create(
            messages=messages,
            **filtered_kwargs,
        )
        output: OutputType = completion.choices[0].message.content or ""
    else:
        tool_kwargs = dict(filtered_kwargs)
        tool_kwargs["tools"] = [func_spec.as_openai_tool_dict]
        tool_kwargs["tool_choice"] = func_spec.openai_tool_choice_dict
        completion = None
        output = None
        try:
            completion = _create(
                messages=messages,
                **tool_kwargs,
            )
            if completion:
                choice = completion.choices[0]
                calls = choice.message.tool_calls or []
                if calls and calls[0].function.name == func_spec.name:
                    output = json.loads(calls[0].function.arguments)
                    jsonschema.validate(output, func_spec.json_schema)
                elif choice.message.content:
                    parsed = _extract_json(choice.message.content)
                    if parsed is not None:
                        jsonschema.validate(parsed, func_spec.json_schema)
                        output = parsed
        except (openai.BadRequestError, json.JSONDecodeError, jsonschema.ValidationError) as exc:
            logger.info(f"tool-call path unavailable on local server ({exc}); using JSON fallback")
        if output is None:
            output = _json_fallback(messages, func_spec, filtered_kwargs)
    req_time = time.time() - t0

    usage = getattr(completion, "usage", None) if completion else None
    in_tokens = getattr(usage, "prompt_tokens", 0) or 0
    out_tokens = getattr(usage, "completion_tokens", 0) or 0
    info = {
        "system_fingerprint": getattr(completion, "system_fingerprint", None) if completion else None,
        "model": getattr(completion, "model", filtered_kwargs.get("model")) if completion else filtered_kwargs.get("model"),
        "created": getattr(completion, "created", None) if completion else None,
    }
    return output, req_time, in_tokens, out_tokens, info
