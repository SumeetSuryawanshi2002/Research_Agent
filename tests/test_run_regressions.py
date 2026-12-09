"""Regressions from the first full V100 runs (2026-12-07): interpreter time limit, tool message format,
VLM path handling, run deliverables."""

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import freephdlabor.utils  # noqa: E402,F401  (package import order)


# --- 1. the 30 s smolagents execution limit must not apply to agent code blocks -------------------------------

def test_workspace_executor_has_no_time_limit_by_default(tmp_path, monkeypatch):
    from freephdlabor.interpreters import WorkspacePythonExecutor

    monkeypatch.delenv("FREEPHDLABOR_EXEC_TIMEOUT", raising=False)
    ex = WorkspacePythonExecutor(workspace_dir=str(tmp_path))
    assert ex.timeout_seconds is None


@pytest.mark.parametrize("raw,expected", [("600", 600), ("0", None), ("", None), ("abc", None), ("1.5", 1)])
def test_workspace_executor_timeout_env(tmp_path, monkeypatch, raw, expected):
    from freephdlabor.interpreters import WorkspacePythonExecutor

    monkeypatch.setenv("FREEPHDLABOR_EXEC_TIMEOUT", raw)
    assert WorkspacePythonExecutor(workspace_dir=str(tmp_path)).timeout_seconds == expected


def test_workspace_executor_explicit_timeout_wins(tmp_path, monkeypatch):
    from freephdlabor.interpreters import WorkspacePythonExecutor

    monkeypatch.setenv("FREEPHDLABOR_EXEC_TIMEOUT", "600")
    assert WorkspacePythonExecutor(workspace_dir=str(tmp_path), timeout_seconds=5).timeout_seconds == 5


# --- 2. tools must build messages in the list form (ollama_chat models flatten messages to text) ---------------

class _FlatteningModel:
    """Mimics what smolagents' LiteLLMModel does for ollama_chat/* before the request: flatten to text."""

    def __init__(self, reply: str):
        self.reply = reply
        self.seen = None

    def generate(self, messages, **_):
        from smolagents.models import ChatMessage, get_clean_message_list

        self.seen = get_clean_message_list(messages, flatten_messages_as_text=True)
        return ChatMessage(role="assistant", content=self.reply)

    __call__ = generate


def test_chat_message_helper_survives_flattening():
    from smolagents.models import get_clean_message_list

    from freephdlabor.toolkits.model_utils import chat_message

    out = get_clean_message_list([chat_message("system", "sys"), chat_message("user", "hi")], flatten_messages_as_text=True)
    assert out[0]["content"] == "sys" and out[1]["content"] == "hi"


def test_generate_and_refine_idea_tools_work_with_flattening_model():
    from freephdlabor.toolkits.generate_idea_tool import GenerateIdeaTool
    from freephdlabor.toolkits.refine_idea_tool import RefineIdeaTool

    idea = {"Name": "x", "Title": "X", "Experiment": "e", "Technical_Details": "t", "Rationale": "r", "Implementation_Plan": "p"}
    reply = "THOUGHT:\nok\n\nNEW IDEA JSON:\n```json\n" + json.dumps(idea) + "\n```"
    gen = GenerateIdeaTool(model=_FlatteningModel(reply))
    out = json.loads(gen.forward(task_description="improve RAG", seed_ideas_json=json.dumps({"seed_ideas": ["a", "b"]})))
    assert "error" not in out, out
    assert out["Name"] == "x"
    assert "improve RAG" in gen.model.seen[0]["content"]

    ref = RefineIdeaTool(model=_FlatteningModel(reply))
    out = json.loads(ref.forward(idea_to_refine_json=json.dumps(idea), reflection_prompt="be concrete"))
    assert "error" not in out, out


def test_no_tool_builds_chat_messages_with_string_content():
    """Every ChatMessage a tool sends to a model must go through chat_message()."""
    import re

    bad = []
    for path in Path(ROOT, "freephdlabor", "toolkits").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if re.search(r"ChatMessage\(\s*role=", text) and path.name != "model_utils.py":
            bad.append(str(path.relative_to(ROOT)))
    assert not bad, f"use freephdlabor.toolkits.model_utils.chat_message in: {bad}"


# --- 3. VLM tool: directories and bare filenames -------------------------------------------------------------

def _vlm_tool(workspace):
    from freephdlabor.toolkits.writeup.vlm_document_analysis_tool import VLMDocumentAnalysisTool

    return VLMDocumentAnalysisTool(working_dir=str(workspace))


def test_vlm_tool_resolves_bare_filename_and_directory(tmp_path):
    papers = tmp_path / "ideation_agent" / "downloaded_papers"
    papers.mkdir(parents=True)
    (papers / "2401.01234v2.pdf").write_bytes(b"%PDF-1.4\n")
    (papers / "2402.00001v1.pdf").write_bytes(b"%PDF-1.4\n")
    (papers / "notes.txt").write_text("x", encoding="utf-8")
    tool = _vlm_tool(tmp_path)
    assert tool._safe_path("2401.01234v2.pdf") == str(papers / "2401.01234v2.pdf")
    assert tool._safe_path("downloaded_papers/2401.01234v2.pdf") == str(papers / "2401.01234v2.pdf")
    assert [os.path.basename(p) for p in tool._documents_in(str(papers))] == ["2401.01234v2.pdf", "2402.00001v1.pdf"]
    with pytest.raises(FileNotFoundError, match="does not exist"):
        tool._safe_path("missing.pdf")


def test_vlm_tool_rejects_ambiguous_bare_filename(tmp_path):
    for sub in ("a", "b"):
        (tmp_path / sub).mkdir()
        (tmp_path / sub / "paper.pdf").write_bytes(b"%PDF-1.4\n")
    with pytest.raises(FileNotFoundError, match="ambiguous"):
        _vlm_tool(tmp_path)._safe_path("paper.pdf")


# --- 4. the UI points at the run's deliverables, not at downloaded literature ----------------------------------

def test_deliverables_ignore_downloaded_papers(tmp_path):
    from ui import inspect_run

    lit = tmp_path / "ideation_agent" / "downloaded_papers"
    lit.mkdir(parents=True)
    (lit / "2401.01234v2.pdf").write_bytes(b"%PDF")
    d = inspect_run.deliverables(tmp_path)
    assert d["paper"] is None and d["pdfs"] == [] and d["idea"] is None

    (tmp_path / "working_idea.json").write_text("{}", encoding="utf-8")
    pw = tmp_path / "paper_workspace"
    pw.mkdir()
    (pw / "final_paper.pdf").write_bytes(b"%PDF")
    (pw / "final_paper.tex").write_text("x", encoding="utf-8")
    (pw / "figures").mkdir()
    (pw / "figures" / "loss.png").write_bytes(b"\x89PNG")
    exp = tmp_path / "experimentation_agent" / "experiment_results"
    exp.mkdir(parents=True)
    (exp / "experiment_results.json").write_text("{}", encoding="utf-8")
    rv = tmp_path / "reviewer_agent"
    rv.mkdir()
    (rv / "review_report.md").write_text("score 7", encoding="utf-8")
    d = inspect_run.deliverables(tmp_path)
    assert d["paper"]["path"] == "paper_workspace/final_paper.pdf"
    assert d["latex"] == "paper_workspace/final_paper.tex"
    assert d["idea"] == "working_idea.json"
    assert d["experiments"] == ["experimentation_agent/experiment_results/experiment_results.json"]
    assert d["reviews"] == ["reviewer_agent/review_report.md"]
    assert d["figures"] == 1
    assert inspect_run.summary(tmp_path)["deliverables"]["paper"]["path"] == "paper_workspace/final_paper.pdf"


# --- Steps timeline: agent attribution, sessions, nesting, live activity -----------------------------------------

def _write_timeline(ws, legacy_first=True):
    """Two launcher sessions in one shared backup file: the first in the old format (no agent field), the second new."""
    from datetime import datetime
    (ws / "memory_backup").mkdir(parents=True)
    T = 1_000_000.0
    steps, calls = [], []

    def call(agent, ts, out):
        calls.append({"timestamp": datetime.fromtimestamp(ts).isoformat(), "agent_name": agent, "status": "success",
                      "input": {"messages": []}, "output": {"content": out, "token_usage": {}, "duration_ms": 1}})

    def step(agent, n, start, end, code, legacy, pid=None, error=None, final=False):
        e = {"timestamp": end, "step_number": n, "step_type": "ActionStep",
             "data": {"timing": {"start_time": start, "end_time": end}, "code_action": code, "model_output": "Thought: t\n```python\n" + code + "\n```",
                      "tool_calls": [code], "observations": "", "error": error, "is_final_answer": final}}
        if not legacy:
            e["agent"], e["pid"] = agent, pid
        steps.append(e)

    m1 = 'r = ideation_agent(task="Find an idea about dropout")\nprint(r)'
    call("manager_agent", T + 1, "```python\n" + m1 + "\n```")
    call("ideation_agent", T + 11, "```python\nweb_search(query='x')\n```")
    step("ideation_agent", 1, T + 10, T + 50, "web_search(query='x')", legacy_first)
    call("ideation_agent", T + 61, "```python\nfinal_answer('idea')\n```")
    step("ideation_agent", 2, T + 60, T + 70, "final_answer('idea')", legacy_first, final=True)
    step("manager_agent", 1, T, T + 80, m1, legacy_first)
    call("manager_agent", T + 81, "```python\nexperimentation_agent(task='run it')\n```")
    step("manager_agent", 2, T + 80, T + 90, "experimentation_agent(task='run it')", legacy_first, error="ExecutionTimeoutError: 30 s")
    # session 2 (resumed): manager step 1 is still in progress, experimentation_agent finished one step
    S = T + 1000
    call("manager_agent", S + 1, "Thought: resume\n```python\nres = experimentation_agent(task=\"\"\"Run stage 1\"\"\")\n```")
    call("experimentation_agent", S + 11, "```python\nRunExperimentTool(idea_file='working_idea.json')\n```")
    step("experimentation_agent", 1, S + 10, S + 500, "RunExperimentTool(idea_file='working_idea.json')", False, pid=777)
    (ws / "memory_backup" / "full_conversation_backup.jsonl").write_text("\n".join(json.dumps(e) for e in steps) + "\n", encoding="utf-8")
    (ws / "agent_llm_calls.jsonl").write_text("\n".join(json.dumps(c) for c in calls) + "\n", encoding="utf-8")
    return T, S


def test_steps_attribute_agents_sessions_and_parents(tmp_path):
    from ui import inspect_run
    T, S = _write_timeline(tmp_path)
    steps = inspect_run.steps(tmp_path)
    assert [(s["session"], s["agent"], s["step"]) for s in steps] == [
        (1, "manager_agent", 1), (1, "ideation_agent", 1), (1, "ideation_agent", 2), (1, "manager_agent", 2), (2, "experimentation_agent", 1)]
    m1 = steps[0]
    assert m1["delegations"] == [{"agent": "ideation_agent", "task": "Find an idea about dropout"}]
    assert steps[1]["parent"] == m1["key"] and steps[2]["parent"] == m1["key"]
    assert steps[1]["tools"] == ["web_search"] and steps[2]["is_final_answer"]
    assert steps[3]["error"].startswith("ExecutionTimeoutError")
    assert steps[4]["parent"] is None and steps[4]["pid"] == 777


def test_activity_reconstructs_the_step_in_progress(tmp_path):
    from ui import inspect_run
    T, S = _write_timeline(tmp_path)
    act = inspect_run.activity(tmp_path, running=True)
    cur = act["current"]
    assert cur["agent"] == "manager_agent" and cur["session"] == 2 and cur["step"] == 1
    assert cur["delegations"] == [{"agent": "experimentation_agent", "task": "Run stage 1"}]
    assert cur["worker_steps_done"] == 1 and cur["worker_errors"] == 0
    assert act["active_agent"] == "experimentation_agent"
    assert [a["agent"] for a in act["agents"]][0] == "manager_agent"
    by = {a["agent"]: a for a in act["agents"]}
    assert by["ideation_agent"]["steps"] == 2 and by["manager_agent"]["errors"] == 1
    assert act["sessions"] == [1, 2]


def test_delegation_parser_handles_quote_styles_and_nested_parens():
    from ui.inspect_run import delegations_in, tools_in
    code = "x = f(1)\nout = writeup_agent(task='''Write (the) paper''', extra=g(2))\nreviewer_agent(task=\"Review\")\nprint(out)"
    assert delegations_in(code) == [{"agent": "writeup_agent", "task": "Write (the) paper"}, {"agent": "reviewer_agent", "task": "Review"}]
    assert tools_in(code, {"writeup_agent", "reviewer_agent"}) == ["f", "g"]


def test_step_backup_entries_carry_agent_and_pid(tmp_path):
    """Every agent appends to the same backup file, so each entry must say which agent took the step."""
    import os
    from types import SimpleNamespace
    from freephdlabor.agents.context_compaction import AutomaticContextCompactor
    agent = SimpleNamespace(agent_name="writeup_agent", workspace_dir=str(tmp_path), model=None)
    comp = AutomaticContextCompactor(agent, max_tokens=1000)
    step = SimpleNamespace(step_number=3, timing=SimpleNamespace(start_time=1.0, end_time=2.0), tool_calls=None, observations="o",
                           model_output="m", action_output=None, error=None, is_final_answer=False, code_action="print(1)", observations_images=None)
    comp.backup_action_step(step, 3)
    line = json.loads((tmp_path / "memory_backup" / "full_conversation_backup.jsonl").read_text().strip())
    assert line["agent"] == "writeup_agent" and line["pid"] == os.getpid() and line["step_number"] == 3
