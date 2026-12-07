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
