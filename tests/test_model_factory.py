import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from freephdlabor import model_factory as mf  # noqa: E402
from freephdlabor.config import load_llm_config  # noqa: E402


def _cfg(**overrides):
    cfg = {
        "open_only": True,
        "endpoints": {
            "ollama": {"provider": "ollama", "api_base": "http://127.0.0.1:11434"},
            "vllm": {"provider": "vllm", "api_base": "http://gpu:8000/v1", "api_key": "EMPTY"},
        },
        "roles": {
            "default": {"endpoint": "ollama", "model": "qwen3:4b", "context_length": 16384, "max_tokens": 1024, "family": "qwen"},
            "reviewer": {"endpoint": "vllm", "model": "Qwen/Qwen3-14B", "family": "qwen"},
        },
        "vlm": {"endpoint": "ollama", "model": "qwen2.5vl:3b"},
        "run_experiment_tool": {"endpoint": "vllm", "code_model": "Qwen/Qwen3-14B", "feedback_model": "Qwen/Qwen3-14B"},
    }
    cfg.update(overrides)
    return cfg


def test_role_inheritance_and_prefixes():
    rm = mf.build_role_models(_cfg())
    assert rm.spec("manager").litellm_model_id == "ollama_chat/qwen3:4b"
    assert rm.spec("manager").context_length == 16384
    assert rm.spec("reviewer").litellm_model_id == "hosted_vllm/Qwen/Qwen3-14B"
    assert rm.spec("unknown_role").model == "qwen3:4b"


def test_models_share_instances_when_specs_match():
    rm = mf.build_role_models(_cfg())
    assert rm.get("manager") is rm.get("writeup")
    assert rm.get("manager") is not rm.get("reviewer")


def test_litellm_kwargs_for_ollama_and_vllm():
    rm = mf.build_role_models(_cfg())
    m = rm.get("manager")
    assert m.api_base == "http://127.0.0.1:11434"
    assert m.kwargs["num_ctx"] == 16384
    assert m.kwargs["max_tokens"] == 1024
    assert m.context_limit == 16384
    r = rm.get("reviewer")
    assert r.api_base == "http://gpu:8000/v1"
    assert "num_ctx" not in r.kwargs


def test_open_only_refuses_proprietary_models():
    cfg = _cfg()
    cfg["roles"]["default"]["model"] = "gpt-5.6"
    with pytest.raises(mf.OpenOnlyViolation):
        mf.build_role_models(cfg)
    cfg = _cfg()
    cfg["run_experiment_tool"]["code_model"] = "claude-opus-5"
    with pytest.raises(mf.OpenOnlyViolation):
        mf.experiment_tool_env(cfg)


def test_open_only_false_allows_legacy_schema(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    rm = mf.build_role_models({"open_only": False, "main_agents": {"model": "gpt-5.6"}})
    assert rm.get("manager") is rm.get("reviewer")


def test_experiment_env_uses_openai_compatible_base():
    env = mf.experiment_tool_env(_cfg())
    assert env["RUN_EXPERIMENT_API_BASE"] == "http://gpu:8000/v1"
    assert env["RUN_EXPERIMENT_CODE_MODEL"] == "Qwen/Qwen3-14B"
    cfg = _cfg()
    cfg["run_experiment_tool"]["endpoint"] = "ollama"
    assert mf.experiment_tool_env(cfg)["RUN_EXPERIMENT_API_BASE"] == "http://127.0.0.1:11434/v1"


def test_vlm_env():
    env = mf.vlm_env(_cfg())
    assert env["FREEPHDLABOR_VLM_MODEL"] == "qwen2.5vl:3b"
    assert env["FREEPHDLABOR_VLM_API_BASE"].endswith("/v1")


def test_expand_env_defaults(monkeypatch):
    monkeypatch.delenv("X_HOST", raising=False)
    assert mf.expand_env("${X_HOST:-http://a:1}") == "http://a:1"
    monkeypatch.setenv("X_HOST", "http://b:2")
    assert mf.expand_env("${X_HOST:-http://a:1}") == "http://b:2"
    assert mf.expand_env("${X_HOST}") == "http://b:2"


def test_unknown_endpoint_or_provider_rejected():
    cfg = _cfg()
    cfg["roles"]["reviewer"]["endpoint"] = "nope"
    with pytest.raises(ValueError):
        mf.build_role_models(cfg)
    cfg = _cfg()
    cfg["endpoints"]["ollama"]["provider"] = "azure"
    with pytest.raises(ValueError):
        mf.build_role_models(cfg)


@pytest.mark.parametrize("profile", ["dev", "v100-ollama", "v100-vllm"])
def test_shipped_profiles_load(profile, monkeypatch):
    monkeypatch.chdir(ROOT)
    cfg = load_llm_config(profile=profile)
    rm = mf.build_role_models(cfg)
    assert rm.spec("default").model
    env = {}
    env.update(mf.experiment_tool_env(cfg))
    env.update(mf.vlm_env(cfg))
    assert "RUN_EXPERIMENT_API_BASE" in env and "FREEPHDLABOR_VLM_MODEL" in env
    for value in env.values():
        assert not mf.is_proprietary_model(value) or value.startswith("http")


def test_apply_profile_env_exports_search_model(monkeypatch):
    for var in ("LITELLM_SEARCH_MODEL_ID", "LITELLM_SEARCH_API_BASE", "FREEPHDLABOR_EXECUTOR"):
        monkeypatch.delenv(var, raising=False)
    env = mf.apply_profile_env(_cfg())
    assert env["LITELLM_SEARCH_MODEL_ID"] == "ollama_chat/qwen3:4b"
    assert env["LITELLM_SEARCH_API_BASE"] == "http://127.0.0.1:11434"
    assert env["FREEPHDLABOR_EXECUTOR"] == "local"
    assert os.environ["LITELLM_SEARCH_MODEL_ID"] == "ollama_chat/qwen3:4b"


def test_web_search_tool_builds_without_any_search_backend(monkeypatch):
    for var in ("SERPER_API_KEY", "SEARXNG_INSTANCE_URL", "SEARCH_PROVIDER"):
        monkeypatch.delenv(var, raising=False)
    import freephdlabor.utils  # noqa: F401  (upstream package has a cycle; the launcher imports utils first)
    from freephdlabor.toolkits.general_tools.open_deep_search.ods_tool import OpenDeepSearchTool

    tool = OpenDeepSearchTool(model_name="ollama_chat/qwen3:4b")
    assert tool.search_tool is None and not tool.configured
    assert "unavailable" in tool.forward("anything").lower()
    monkeypatch.setenv("SEARXNG_INSTANCE_URL", "http://127.0.0.1:8080")
    tool = OpenDeepSearchTool(model_name="ollama_chat/qwen3:4b")
    assert tool.search_provider == "searxng" and tool.configured


def test_ollama_reranker_ranks_by_cosine(monkeypatch):
    import freephdlabor.utils  # noqa: F401
    from freephdlabor.toolkits.general_tools.open_deep_search.ranking_models import ollama_rerank

    vectors = {"q": [1.0, 0.0], "near": [0.9, 0.1], "far": [0.0, 1.0]}

    class _Resp:
        def __init__(self, payload):
            self._p = payload

        def raise_for_status(self):
            pass

        def json(self):
            return self._p

    def fake_post(url, json, timeout):
        assert url.endswith("/api/embed") and json["model"] == "test-embed"
        return _Resp({"embeddings": [vectors[t] for t in json["input"]]})

    monkeypatch.setattr(ollama_rerank.requests, "post", fake_post)
    monkeypatch.setenv("ODS_EMBED_MODEL", "test-embed")
    monkeypatch.setenv("OLLAMA_HOST_URL", "http://127.0.0.1:11435")
    r = ollama_rerank.OllamaSemanticSearcher()
    assert r.api_base == "http://127.0.0.1:11435"
    ranked = r.rerank("q", ["far", "near"], top_k=2, normalize="none")
    assert [d["document"] for d in ranked] == ["near", "far"]


def test_search_tool_reranker_from_env(monkeypatch):
    import freephdlabor.utils  # noqa: F401
    from freephdlabor.toolkits.general_tools.open_deep_search.ods_tool import OpenDeepSearchTool

    for var in ("SERPER_API_KEY", "SEARXNG_INSTANCE_URL", "SEARCH_PROVIDER", "ODS_RERANKER"):
        monkeypatch.delenv(var, raising=False)
    assert OpenDeepSearchTool(model_name="ollama_chat/x").reranker == "ollama"
    monkeypatch.setenv("ODS_RERANKER", "infinity")
    assert OpenDeepSearchTool(model_name="ollama_chat/x").reranker == "infinity"
