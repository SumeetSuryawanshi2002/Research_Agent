"""Regressions from the fifth V100 run (2026-12-09): the manager looped for hours on FileNotFoundError, the
experiment runner launched on a failed idea conversion, LiteLLM's 600 s timeout aborted a thinking model, SearXNG
answered 403, and workers chained whole plans into one block."""

import json
import os
import sys

import pytest
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import freephdlabor.utils  # noqa: E402,F401  (package import order)


def test_create_file_with_content_makes_parent_directories(tmp_path):
    from freephdlabor.toolkits.general_tools.file_editing.file_editing_tools import CreateFileWithContent
    tool = CreateFileWithContent(working_dir=str(tmp_path))
    assert tool.forward("paper_workspace/notes/structure_analysis.txt", "hello") == "File created successfully."
    assert (tmp_path / "paper_workspace" / "notes" / "structure_analysis.txt").read_text(encoding="utf-8") == "hello"
    assert tool.forward("top.md", "x") == "File created successfully."
    assert "leaves the workspace" in tool.forward("../escape.txt", "x")


def test_searxng_403_explains_the_json_format(monkeypatch):
    from freephdlabor.toolkits.general_tools.open_deep_search.serp_search import serp_search as ss

    class _Resp:
        status_code = 403

        def raise_for_status(self):
            err = requests.HTTPError("403 Client Error: FORBIDDEN")
            err.response = self
            raise err

    monkeypatch.setattr(ss.requests, "get", lambda *a, **k: _Resp())
    api = ss.SearXNGAPI(config=ss.SearXNGConfig(instance_url="http://127.0.0.1:8888"))
    res = api.get_sources("pneumonia")
    assert res.failed and "403" in res.error and "'- json'" in res.error


def test_idea_standardization_accepts_python_dict_literal(monkeypatch):
    from freephdlabor.toolkits.idea_standardization_tool import IdeaStandardizationTool
    tool = IdeaStandardizationTool(model=None)
    seen = {}
    monkeypatch.setattr(tool, "_llm_based_conversion", lambda d: seen.update(d) or {"Name": "ok", "Title": "t", "Short Hypothesis": "h", "Abstract": "a", "Experiments": []})
    out = json.loads(tool.forward(str({"Name": "Pneumonia Etiology Analysis", "Title": "T", "Experiment": "E"})))
    assert out[0]["Name"] == "ok" and seen["Name"] == "Pneumonia Etiology Analysis"


def test_run_experiment_tool_refuses_failed_conversion(tmp_path):
    from freephdlabor.toolkits.run_experiment_tool import RunExperimentTool
    tool = RunExperimentTool(workspace_dir=str(tmp_path))
    failed = [{"Name": "conversion_failed", "Title": "Research Idea Conversion Failed", "Short Hypothesis": "x",
               "Abstract": "Conversion error: Expecting property name enclosed in double quotes", "Experiments": ["Manual intervention required"]}]
    out = json.loads(tool.forward(json.dumps(failed)))
    assert out["status"] == "failure" and "nothing was run" in out["summary"] and "IdeaStandardizationTool" in out["recommendation"]


def test_model_factory_timeout_and_think_mapping():
    from freephdlabor.model_factory import DEFAULT_REQUEST_TIMEOUT, Endpoint, RoleSpec, make_litellm_model
    ep = Endpoint(name="ollama", provider="ollama", api_base="http://127.0.0.1:11435", api_key="EMPTY")
    plain = make_litellm_model(RoleSpec(role="manager", endpoint=ep, model="qwen3:32b"))
    assert plain.kwargs["timeout"] == DEFAULT_REQUEST_TIMEOUT and "reasoning_effort" not in plain.kwargs
    tuned = make_litellm_model(RoleSpec(role="manager", endpoint=ep, model="qwen3:32b", extra={"timeout": 900, "think": False}))
    assert tuned.kwargs["timeout"] == 900 and tuned.kwargs["reasoning_effort"] == "none" and "think" not in tuned.kwargs
    on = make_litellm_model(RoleSpec(role="manager", endpoint=ep, model="qwen3:32b", extra={"think": "high"}))
    assert on.kwargs["reasoning_effort"] == "high"


def test_v100_profile_sets_timeout_and_no_think(monkeypatch):
    import freephdlabor.model_factory as mf
    monkeypatch.chdir(ROOT)
    cfg = mf.load_profile("v100-ollama")
    specs = mf.parse_role_specs(cfg, mf.parse_endpoints(cfg))
    assert specs["manager"].extra["timeout"] == 1800 and specs["manager"].extra["think"] is False
    assert mf.make_litellm_model(specs["manager"]).kwargs["reasoning_effort"] == "none"


def test_manager_rules_break_retry_loops():
    from freephdlabor.prompts.manager_instructions import MANAGER_OPERATING_RULES
    assert "NEVER re-run a code block that just failed" in MANAGER_OPERATING_RULES
    assert "three consecutive failed steps" in MANAGER_OPERATING_RULES
    assert "paper_workspace/*" in MANAGER_OPERATING_RULES


@pytest.mark.parametrize("module, name", [
    ("experimentation_instructions", "EXPERIMENTATION_INSTRUCTIONS"),
    ("resource_preparation_instructions", "RESOURCE_PREPARATION_INSTRUCTIONS"),
    ("writeup_instructions", "WRITEUP_INSTRUCTIONS"),
    ("reviewer_instructions", "REVIEWER_INSTRUCTIONS"),
    ("proofreading_instructions", "PROOFREADING_INSTRUCTIONS"),
])
def test_every_worker_prompt_starts_with_the_shared_rules(module, name):
    import importlib
    from freephdlabor.prompts.worker_rules import WORKER_OPERATING_RULES
    text = getattr(importlib.import_module(f"freephdlabor.prompts.{module}"), name)
    assert text.startswith(WORKER_OPERATING_RULES)
    assert "ONE tool call per code block" in text[:600] and "NEVER call `final_answer`" in text[:1200]
    assert f'"{module.replace("_instructions", "_agent")}"' in text or module == "proofreading_instructions"
