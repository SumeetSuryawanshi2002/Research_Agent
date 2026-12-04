"""Tests for the OpenAI-compatible local-model path in the vendored AI-Scientist-v2 code."""
import json
import os
import sys
import types

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "external_tools", "run_experiment_tool"))


@pytest.fixture(autouse=True)
def local_env(monkeypatch):
    monkeypatch.setenv("RUN_EXPERIMENT_API_BASE", "http://127.0.0.1:11434/v1")
    monkeypatch.setenv("RUN_EXPERIMENT_API_KEY", "EMPTY")
    yield


def test_is_local_model_rules(monkeypatch):
    from ai_scientist import local_models as lm

    assert lm.is_local_model("qwen3:4b")
    assert lm.is_local_model("Qwen/Qwen3-32B-GPTQ-Int4")
    assert lm.is_local_model("local/gpt-oss:20b")  # explicit prefix wins
    assert not lm.is_local_model("gpt-5.6")
    assert not lm.is_local_model("claude-opus-5")
    monkeypatch.delenv("RUN_EXPERIMENT_API_BASE")
    assert not lm.is_local_model("qwen3:4b")
    assert lm.is_local_model("local/qwen3:4b")
    assert lm.strip_local_prefix("local/qwen3:4b") == "qwen3:4b"


def test_create_client_points_at_local_server():
    from ai_scientist.llm import create_client

    client, model = create_client("qwen3:4b")
    assert str(client.base_url).rstrip("/") == "http://127.0.0.1:11434/v1"
    assert model == "qwen3:4b"


class _FakeCompletions:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        content, tool_calls = self.responses.pop(0)
        fn = types.SimpleNamespace(name="pick", arguments=json.dumps(tool_calls)) if tool_calls else None
        tc = [types.SimpleNamespace(function=fn)] if fn else []
        msg = types.SimpleNamespace(content=content, tool_calls=tc)
        usage = types.SimpleNamespace(prompt_tokens=3, completion_tokens=5)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)], usage=usage, system_fingerprint=None, model="fake", created=0)


class _FakeClient:
    def __init__(self, responses):
        self.chat = types.SimpleNamespace(completions=_FakeCompletions(responses))


def _spec():
    from ai_scientist.treesearch.backend.utils import FunctionSpec

    return FunctionSpec(
        name="pick",
        description="pick a thing",
        json_schema={"type": "object", "properties": {"choice": {"type": "string"}}, "required": ["choice"]},
    )


def test_backend_local_plain_text(monkeypatch):
    from ai_scientist.treesearch.backend import backend_local as bl

    fake = _FakeClient([("hello", None)])
    monkeypatch.setattr(bl, "_client", fake)
    monkeypatch.setattr(bl, "_setup_client", lambda: None)
    out, _, in_tok, out_tok, info = bl.query("sys", "user", model="local/qwen3:4b", temperature=0.2, max_tokens=50, seed=0)
    assert out == "hello" and in_tok == 3 and out_tok == 5
    sent = fake.chat.completions.calls[0]
    assert sent["model"] == "qwen3:4b" and "seed" not in sent and sent["max_tokens"] == 50


def test_backend_local_tool_call_path(monkeypatch):
    from ai_scientist.treesearch.backend import backend_local as bl

    fake = _FakeClient([(None, {"choice": "a"})])
    monkeypatch.setattr(bl, "_client", fake)
    monkeypatch.setattr(bl, "_setup_client", lambda: None)
    out, *_ = bl.query("sys", "user", func_spec=_spec(), model="qwen3:4b", temperature=0.2)
    assert out == {"choice": "a"}
    assert "tools" in fake.chat.completions.calls[0]


def test_backend_local_json_fallback_when_no_tool_call(monkeypatch):
    from ai_scientist.treesearch.backend import backend_local as bl

    # first call: server ignores tools and answers prose; fallback asks for JSON and gets it
    fake = _FakeClient([("I think a is best.", None), ('```json\n{"choice": "a"}\n```', None)])
    monkeypatch.setattr(bl, "_client", fake)
    monkeypatch.setattr(bl, "_setup_client", lambda: None)
    out, *_ = bl.query("sys", "user", func_spec=_spec(), model="qwen3:4b", temperature=0.2)
    assert out == {"choice": "a"}
    fallback_call = fake.chat.completions.calls[1]
    assert fallback_call["response_format"] == {"type": "json_object"} and "tools" not in fallback_call


def test_backend_local_json_fallback_validates_schema(monkeypatch):
    from ai_scientist.treesearch.backend import backend_local as bl

    fake = _FakeClient([("prose", None), ('{"wrong": 1}', None), ('{"choice": "b"}', None)])
    monkeypatch.setattr(bl, "_client", fake)
    monkeypatch.setattr(bl, "_setup_client", lambda: None)
    out, *_ = bl.query("sys", "user", func_spec=_spec(), model="qwen3:4b", temperature=0.2)
    assert out == {"choice": "b"}
    assert len(fake.chat.completions.calls) == 3


def test_router_sends_local_models_to_local_backend(monkeypatch):
    from ai_scientist.treesearch import backend

    captured = {}

    def fake_query(**kwargs):
        captured.update(kwargs)
        return "ok", 0.0, 1, 1, {}

    monkeypatch.setattr(backend.backend_local, "query", fake_query)
    assert backend.query("sys", "user", model="qwen3:4b", temperature=0.1, max_tokens=99) == "ok"
    assert captured["model"] == "qwen3:4b" and captured["max_tokens"] == 99
