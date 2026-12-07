"""A failed or empty web search must surface as an explicit message, never as an LLM answer from an empty context."""

import asyncio
import sys
import types

import pytest

import freephdlabor.utils  # noqa: F401  (package import order)
from freephdlabor.toolkits.general_tools.open_deep_search.context_building import process_sources_pro
from freephdlabor.toolkits.general_tools.open_deep_search.serp_search.serp_search import SearchResult


class _DummyScraper:
    def __init__(self, *a, **k):
        pass


@pytest.fixture
def agent(monkeypatch):
    monkeypatch.setattr(process_sources_pro, "WebScraper", _DummyScraper)
    from freephdlabor.toolkits.general_tools.open_deep_search import ods_agent

    calls = []
    monkeypatch.setattr(ods_agent, "completion", lambda **kw: calls.append(kw) or _fake_response("LLM ANSWER"))
    a = ods_agent.OpenDeepSearchAgent(
        model="ollama_chat/x", search_provider="searxng", searxng_instance_url="http://127.0.0.1:9", reranker="ollama"
    )
    a._llm_calls = calls
    return a


def _fake_response(text):
    msg = types.SimpleNamespace(content=text)
    return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])


def test_failed_search_returns_message_without_llm(agent, monkeypatch):
    monkeypatch.setattr(agent.serp_search, "get_sources", lambda q, **kw: SearchResult(error="SearXNG API request failed: timeout"))
    answer = asyncio.run(agent.ask("anything", pro_mode=True))
    assert answer.startswith("Web search failed: SearXNG API request failed: timeout")
    assert agent._llm_calls == []


def test_empty_results_return_message_without_llm(agent, monkeypatch):
    empty = {"organic": [], "images": [], "topStories": [], "graph": None, "answerBox": None}
    monkeypatch.setattr(agent.serp_search, "get_sources", lambda q, **kw: SearchResult(data=empty))
    answer = asyncio.run(agent.ask("anything"))
    assert answer.startswith("Web search failed:")
    assert "no results" in answer
    assert agent._llm_calls == []


def test_good_results_reach_llm(agent, monkeypatch):
    data = {"organic": [{"title": "T", "link": "http://x", "snippet": "V100 is compute capability 7.0", "date": ""}],
            "images": [], "topStories": [], "graph": None, "answerBox": None}
    monkeypatch.setattr(agent.serp_search, "get_sources", lambda q, **kw: SearchResult(data=data))
    answer = asyncio.run(agent.ask("V100?", pro_mode=False))
    assert answer == "LLM ANSWER"
    assert "7.0" in agent._llm_calls[0]["messages"][1]["content"]


def test_process_sources_tolerates_missing_data(monkeypatch):
    monkeypatch.setattr(process_sources_pro, "WebScraper", _DummyScraper)
    proc = process_sources_pro.SourceProcessor(reranker="ollama")
    failed = SearchResult(error="boom")
    assert asyncio.run(proc.process_sources(failed, 2, "q", pro_mode=True)) is failed


def test_searxng_timeout_and_engines_from_env(monkeypatch):
    monkeypatch.setenv("SEARXNG_TIMEOUT", "45")
    monkeypatch.setenv("SEARXNG_ENGINES", "")
    import importlib
    from freephdlabor.toolkits.general_tools.open_deep_search.serp_search import serp_search
    importlib.reload(serp_search)
    cfg = serp_search.SearXNGConfig(instance_url="http://127.0.0.1:8888")
    assert cfg.timeout == 45 and cfg.engines == ""
    monkeypatch.delenv("SEARXNG_TIMEOUT")
    monkeypatch.delenv("SEARXNG_ENGINES")
    importlib.reload(serp_search)
    assert serp_search.SearXNGConfig(instance_url="u").timeout == 30
