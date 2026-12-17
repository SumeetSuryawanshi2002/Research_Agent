"""Tenth V100 run (2026-12-17): the manager delegated only the first sentence of the task, so epsilon values, seeds,
epochs and end_stage=1 never reached the ideation agent. The user's own words now travel without a model copying them."""

import importlib.util
import json
import os
import sys
import types

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNNER = os.path.join(ROOT, "external_tools", "run_experiment_tool")
for _p in (ROOT, RUNNER):
    if _p not in sys.path:
        sys.path.insert(0, _p)

if "black" not in sys.modules and importlib.util.find_spec("black") is None:  # formatting only; the dev venv does not carry it
    _black = types.ModuleType("black")
    _black.format_str = lambda code, mode=None: code
    _black.FileMode = lambda: None
    _black.parsing = types.SimpleNamespace(InvalidInput=ValueError)
    sys.modules["black"] = _black

import freephdlabor.utils  # noqa: E402,F401  (package import order)
from freephdlabor.user_task import (USER_TASK_FILE, attach_user_task, load_user_tasks, record_user_task,  # noqa: E402
                                    user_end_stage, user_task_text)

TASK = """Does label smoothing help on CIFAR-10? Compare epsilon in {0.0, 0.05, 0.1, 0.2} with seeds 0 and 1.

Instructions for the experiment:
- The experimentation agent must call RunExperimentTool with end_stage=1."""
IDEA = {"Name": "ls", "Title": "t", "Short Hypothesis": "x", "Abstract": "a CNN", "Experiments": ["e"],
        "Risk Factors and Limitations": ["r"]}


def test_resume_keeps_the_original_task(tmp_path):
    ws = str(tmp_path)
    record_user_task(ws, TASK)
    record_user_task(ws, "Continue with the paper", resume=True)
    record_user_task(ws, "Continue with the paper", resume=True)
    record_user_task(ws, None, resume=True)
    assert load_user_tasks(ws) == [TASK, "Continue with the paper"]
    assert user_task_text(ws).startswith(TASK) and user_task_text(ws).endswith("Continue with the paper")
    record_user_task(ws, "another topic")
    assert load_user_tasks(ws) == ["another topic"]


def test_workspace_without_a_recorded_task_changes_nothing(tmp_path):
    assert attach_user_task("do it", str(tmp_path)) == "do it" and attach_user_task("do it", None) == "do it"
    (tmp_path / USER_TASK_FILE).write_text("{broken", encoding="utf-8")
    assert load_user_tasks(str(tmp_path)) == [] and user_end_stage(str(tmp_path)) is None


def test_task_is_not_attached_twice(tmp_path):
    record_user_task(str(tmp_path), TASK)
    once = attach_user_task("Generate an idea", str(tmp_path))
    assert once.startswith("Generate an idea") and once.count("{0.0, 0.05, 0.1, 0.2}") == 1
    assert attach_user_task(once, str(tmp_path)) == once


@pytest.mark.parametrize("text, stage", [
    ("call it with end_stage=1.", 1), ("use `end_stage`: 2", 2), ("set end_stage to 3", 3), ("END_STAGE = 4", 4),
    ("end_stage=12", None), ("end_stage=1, not end_stage=4", None), ("run stage 1 only", None),
])
def test_end_stage_is_read_from_the_task(tmp_path, text, stage):
    record_user_task(str(tmp_path), text)
    assert user_end_stage(str(tmp_path)) == stage


def test_later_end_stage_wins(tmp_path):
    record_user_task(str(tmp_path), TASK)
    record_user_task(str(tmp_path), "Continue", resume=True)
    assert user_end_stage(str(tmp_path)) == 1
    record_user_task(str(tmp_path), "Now run with end_stage=2", resume=True)
    assert user_end_stage(str(tmp_path)) == 2


class _Model:
    """Stands in for the LLM: answers with fixed code blocks and keeps the prompts it was sent."""
    model_id = "stub"

    def __init__(self, *blocks):
        self.blocks, self.prompts = list(blocks), []

    def generate(self, messages, **kwargs):
        from smolagents.models import ChatMessage, MessageRole
        from smolagents.monitoring import TokenUsage
        self.prompts.append("\n".join(str(m.content) for m in messages))
        return ChatMessage(role=MessageRole.ASSISTANT, content=f"```python\n{self.blocks.pop(0)}\n```",
                           token_usage=TokenUsage(input_tokens=1, output_tokens=1))

    __call__ = generate


@pytest.mark.parametrize("flag", [True, False])
def test_delegation_from_the_managers_code_carries_the_task(tmp_path, flag):
    from freephdlabor.agents.base_research_agent import BaseResearchAgent
    record_user_task(str(tmp_path), TASK)

    class Worker(BaseResearchAgent):
        receives_user_task = flag

    common = dict(workspace_dir=str(tmp_path), tools=[], enable_auto_compaction=False)
    worker_model = _Model('final_answer("idea")')
    worker = Worker(model=worker_model, agent_name="ideation_agent", name="ideation_agent", description="d", **common)
    manager_model = _Model('r = ideation_agent(task="Does label smoothing help?")\nfinal_answer(r)')
    manager = BaseResearchAgent(model=manager_model, agent_name="manager_agent", managed_agents=[worker], **common)
    assert "idea" in str(manager.run("go"))
    assert ("{0.0, 0.05, 0.1, 0.2}" in worker_model.prompts[0]) is flag


def test_only_the_agents_that_shape_the_experiment_get_it():
    from freephdlabor.agents.experimentation_agent import ExperimentationAgent
    from freephdlabor.agents.ideation_agent import IdeationAgent
    from freephdlabor.agents.manager_agent import ManagerAgent
    from freephdlabor.agents.reviewer_agent import ReviewerAgent
    assert IdeationAgent.receives_user_task and ExperimentationAgent.receives_user_task
    assert not ManagerAgent.receives_user_task and not ReviewerAgent.receives_user_task


@pytest.mark.parametrize("agent_value", [None, 4, 1])
def test_run_experiment_uses_the_users_stage_and_words(tmp_path, monkeypatch, capsys, agent_value):
    import freephdlabor.toolkits.run_experiment_tool as rt
    from freephdlabor.toolkits import experiment_env as env
    seen = {}

    def preflight(idea):
        seen["preflight"] = json.loads(idea)
        return {"ok": True}

    def run(cmd, cwd=None, env=None):
        seen["cmd"] = [str(c) for c in cmd]
        with open(os.path.join(cwd, "idea.json"), encoding="utf-8") as fh:
            seen["idea"] = json.load(fh)[0]
        return 1, ["stopped here"]

    monkeypatch.setattr(env, "preflight", preflight)
    monkeypatch.setattr(rt.RunExperimentTool, "_run_streaming", staticmethod(run))
    record_user_task(str(tmp_path), TASK)
    rt.RunExperimentTool(workspace_dir=str(tmp_path)).forward(json.dumps([IDEA]), end_stage=agent_value)
    assert "Configured to run stages 1-1" in capsys.readouterr().out
    at = next(i for i, c in enumerate(seen["cmd"]) if "end_stage" in c or "end-stage" in c)
    assert "1" in (seen["cmd"][at].partition("=")[2] or seen["cmd"][at + 1])
    assert seen["idea"]["User Requirements"] == TASK
    assert "User Requirements" not in seen["preflight"]


def test_code_writer_prompt_contains_the_users_words(tmp_path):
    from ai_scientist.treesearch.agent_manager import AgentManager
    cfg = types.SimpleNamespace(end_stage=1, agent=types.SimpleNamespace(
        steps=5, stages=types.SimpleNamespace(), search=types.SimpleNamespace(num_drafts=2)))
    with_task = AgentManager(json.dumps({**IDEA, "User Requirements": TASK}), cfg, tmp_path)
    prompt = with_task._curate_task_desc(with_task.current_stage)
    assert "{0.0, 0.05, 0.1, 0.2}" in prompt and "follow them exactly" in prompt
    without = AgentManager(json.dumps(IDEA), cfg, tmp_path)
    assert "Original request" not in without._curate_task_desc(without.current_stage)


def test_launcher_records_the_unframed_task(tmp_path, monkeypatch):
    import freephdlabor.user_task as ut
    import launch_multiagent

    class Stop(BaseException):
        pass

    original = ut.record_user_task

    def record(*args, **kwargs):
        original(*args, **kwargs)
        raise Stop

    monkeypatch.setattr(ut, "record_user_task", record)
    monkeypatch.setattr(sys, "argv", ["launch_multiagent.py", "--no-log-redirect", "--profile", "v100-ollama",
                                      "--callback-port", "5297", "--workspace", str(tmp_path), "--task", TASK])
    saved = dict(os.environ)
    try:
        with pytest.raises(Stop):
            launch_multiagent.main()
    finally:
        os.environ.clear()
        os.environ.update(saved)
    assert load_user_tasks(str(tmp_path)) == [TASK]
