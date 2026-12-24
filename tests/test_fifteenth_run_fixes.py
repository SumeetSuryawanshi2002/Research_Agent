"""Regressions from the fifteenth V100 run (2026-12-23). The experiment ran, the paper compiled at the first
attempt, and then:

* the write-up agent's answer was refused with "No specific issues identified, but PDF marked as not
  publication-ready". The closing check read `overall_assessment.publication_ready`, a field the PDF checker
  never returned, so no compiled paper could pass and every write-up would be reported as failed;
* the content check counted 4,559 characters against a floor of 6,000: the conclusion was not counted, text after
  an escaped percent sign was dropped as a comment, and its advice ("add a related work section", "papers need
  3-5 figures") asked for things this pipeline does not make;
* the search for the paper's own topic, "label smoothing", returned "found: 0" because arXiv timed out and
  Semantic Scholar was rate-limited. The agent read that as "no such papers" and went on;
* the control panel showed Experiments and Resources as not done and "Experiment results: not yet": step
  backups carried class names ("WriteupAgent") that the panel did not recognise, and it looked for a results
  file the experiment runner never writes.
"""

import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import freephdlabor.utils  # noqa: E402,F401  (package import order)
from freephdlabor import paper_workspace as pw  # noqa: E402
from test_thirteenth_run_review import _paper, _workspace  # noqa: E402
from test_twelfth_run_fixes import _Model, make_experiment  # noqa: E402


# ---- 1. the PDF check ----------------------------------------------------------------------------------------------

def _pdf(path, text, with_image=True):
    """A real PDF with one page of text and, if asked, one embedded picture."""
    fitz = pytest.importorskip("fitz")
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    if with_image:
        pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 80, 60))
        pix.clear_with(200)
        page.insert_image(fitz.Rect(72, 150, 232, 270), pixmap=pix)
    doc.save(str(path))
    doc.close()


def _writeup_agent(tmp_path, monkeypatch, vlm_answer="The plot shows accuracy for each epsilon. Axes are labelled."):
    from freephdlabor.agents.writeup_agent import WriteupAgent
    from freephdlabor.toolkits.writeup.vlm_document_analysis_tool import VLMDocumentAnalysisTool
    asked = []

    def analyse(self, image_path, questions):
        asked.append(image_path)
        return {"status": "success", "response": vlm_answer, "questions_asked": len(questions)}

    monkeypatch.setattr(VLMDocumentAnalysisTool, "_analyze_image_with_questions", analyse)
    agent = WriteupAgent(model=_Model(), workspace_dir=str(tmp_path), name="writeup_agent", description="d",
                         enable_auto_compaction=False)
    return agent, asked


def test_a_compiled_paper_passes_the_closing_check(tmp_path, monkeypatch, capsys):
    _paper(tmp_path, "Accuracy was 0.6841.")
    _pdf(tmp_path / "paper_workspace" / "final_paper.pdf", "Label smoothing and calibration. Accuracy was 0.6841.")
    agent, asked = _writeup_agent(tmp_path, monkeypatch)
    assert agent._validate_writeup_success_criteria("done", None) is True
    out = capsys.readouterr().out
    # since the sixteenth run the PDF is read by code: no vision-model call in the closing check
    assert asked == [] and "PDF opens (1 pages)" in out
    assert "SUCCESS CRITERIA VERIFIED" in out and "TERMINATION BLOCKED" not in out


def test_pdf_checker_says_whether_the_paper_is_ready(tmp_path, monkeypatch):
    from freephdlabor.toolkits.writeup.vlm_document_analysis_tool import VLMDocumentAnalysisTool
    _writeup_agent(tmp_path, monkeypatch)
    tool = VLMDocumentAnalysisTool(working_dir=str(tmp_path))
    _pdf(tmp_path / "good.pdf", "Results are in Table 1.")
    good = json.loads(tool.forward("good.pdf", "pdf_validation"))
    assert good["publication_ready"] is True and good["blocking_issues"] == [] and good["images_analyzed"] == 1
    _pdf(tmp_path / "bad.pdf", "Label smoothing helps [?]. See Figure ??.")
    bad = json.loads(tool.forward("bad.pdf", "pdf_validation"))
    assert bad["publication_ready"] is False
    assert len(bad["blocking_issues"]) == 1 and "printed as '?'" in bad["blocking_issues"][0]


def test_an_undefined_citation_in_the_pdf_is_reported_with_its_place(tmp_path, monkeypatch, capsys):
    """Fifteenth run: refused. Sixteenth run: that refusal, given twice without naming the mark, ended the
    project. The mark is now reported with its page and surroundings, and the paper goes on to review."""
    _paper(tmp_path, "Accuracy was 0.6841.")
    _pdf(tmp_path / "paper_workspace" / "final_paper.pdf", "Label smoothing helps [?].")
    agent, asked = _writeup_agent(tmp_path, monkeypatch)
    assert agent._validate_writeup_success_criteria("done", None) is True
    assert "PDF note (not a reason to refuse the paper): [?] on page 1" in capsys.readouterr().out
    status = agent.paper_status()
    assert "References and citations: 1 printed without a target in the PDF: [?] on page 1" in status
    assert "Label smoothing helps [?]." in status
    assert "Verdict: PAPER COMPILED, WITH THE DEFECTS LISTED ABOVE" in status and "call reviewer_agent next" in status
    assert asked == []


@pytest.mark.parametrize("text", [
    "Does smoothing help? Is it stable? Why? When? Not always.",       # question marks in the text
    "Is accuracy higher (see Table 1)? Results are in Table 1.",
])
def test_ordinary_question_marks_are_not_marks(tmp_path, monkeypatch, capsys, text):
    _paper(tmp_path, "Accuracy was 0.6841.")
    _pdf(tmp_path / "paper_workspace" / "final_paper.pdf", text)
    agent, _ = _writeup_agent(tmp_path, monkeypatch)
    assert agent._validate_writeup_success_criteria("done", None) is True
    assert "PDF note" not in capsys.readouterr().out
    assert pw.pdf_question_marks(str(tmp_path / "paper_workspace" / "final_paper.pdf")) == []
    assert "none is printed as '??' or '[?]' in the PDF" in agent.paper_status()


def test_a_pdf_that_cannot_be_opened_is_refused(tmp_path, monkeypatch):
    pytest.importorskip("fitz")
    _paper(tmp_path, "Accuracy was 0.6841.")
    with open(tmp_path / "paper_workspace" / "final_paper.pdf", "wb") as fh:
        fh.write(b"not a pdf")
    agent, _ = _writeup_agent(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="final_paper.pdf could not be opened"):
        agent._validate_writeup_success_criteria("done", None)


def test_the_closing_check_does_not_depend_on_the_vision_model(tmp_path, monkeypatch, capsys):
    from freephdlabor.toolkits.writeup.vlm_document_analysis_tool import VLMDocumentAnalysisTool
    _paper(tmp_path, "Accuracy was 0.6841.")
    _pdf(tmp_path / "paper_workspace" / "final_paper.pdf", "Results are in Table 1.")
    agent, _ = _writeup_agent(tmp_path, monkeypatch)

    def broken(self, *args, **kwargs):
        raise RuntimeError("VLM down")

    monkeypatch.setattr(VLMDocumentAnalysisTool, "_analyze_pdf_comprehensively", broken)
    monkeypatch.setattr(VLMDocumentAnalysisTool, "forward", broken)
    assert agent._validate_writeup_success_criteria("done", None) is True
    assert "TERMINATION BLOCKED" not in capsys.readouterr().out
    assert "vlm_document_analysis_tool" not in agent.tools      # and the agent cannot call it on the PDF either


# ---- 2. the length and section check -------------------------------------------------------------------------------

def _sentences(words):
    return ("Label smoothing changes how confident the network is in its answer. " * 40)[:words * 6]


def _short_paper(tmp_path, section_chars, conclusion=True):
    """final_paper.tex with every paragraph on one line, as the model writes it."""
    _workspace(tmp_path)
    folder = tmp_path / "paper_workspace"
    body = lambda n: ("The baseline reaches 60.6\\% accuracy. " + _sentences(200))[:n]  # noqa: E731
    parts = ["\\documentclass{article}", "\\title{Label Smoothing and Calibration}", "\\begin{document}",
             "\\begin{abstract}\n" + body(section_chars) + "\n\\end{abstract}",
             "\\section{Introduction}\n" + body(section_chars) + " \\cite{muller2019when}",
             "\\section{Methods}\n" + body(section_chars),
             "\\section{Results}\n" + body(section_chars)
             + "\n\\begin{figure}\\includegraphics{experiment_data/figures/accuracy_ece_plot.png}\\caption{c}\\end{figure}",
             "\\section{Discussion}\n" + body(section_chars)]
    if conclusion:
        parts.append("\\section{Conclusion}\n" + body(section_chars))
    parts += ["\\bibliography{references}", "\\end{document}"]
    (folder / "final_paper.tex").write_text("\n\n".join(parts), encoding="utf-8")
    (folder / "final_paper.pdf").write_bytes(b"%PDF-1.5")
    from freephdlabor.toolkits.writeup.latex_content_verification_tool import LaTeXContentVerificationTool
    return json.loads(LaTeXContentVerificationTool(working_dir=str(tmp_path)).forward("paper_workspace/final_paper.tex"))


def test_a_short_complete_paper_is_long_enough(tmp_path):
    """Six sections of about 130 words each: the size of the fifteenth run's paper."""
    result = _short_paper(tmp_path, 800)
    sections = result["section_analysis"]
    assert sections["conclusion"]["found"] and sections["discussion"]["found"]
    # text after "60.6\%" is still counted, and so is the conclusion: six sections of 800 characters
    assert sections["abstract"]["content_chars"] > 750 and sections["conclusion"]["content_chars"] > 750
    assert 4500 < sections["total_content_chars"] < 5000 and sections["meets_length_requirement"]
    assert result["success"], result["recommendations"]
    assert result["recommendations"] == []


def test_advice_asks_only_for_what_the_pipeline_makes(tmp_path):
    result = _short_paper(tmp_path, 300, conclusion=False)
    advice = " | ".join(result["recommendations"])
    assert not result["section_analysis"]["meets_length_requirement"] and "Expand content" in advice
    assert "related_work" not in advice and "3-5 figures" not in advice and "Add more figures" not in advice
    assert "Add missing conclusion section" in advice


def test_missing_experiment_figure_is_named_as_such(tmp_path):
    from freephdlabor.toolkits.writeup.latex_content_verification_tool import LaTeXContentVerificationTool
    _short_paper(tmp_path, 800)
    tex = tmp_path / "paper_workspace" / "final_paper.tex"
    text = tex.read_text(encoding="utf-8")
    start, end = text.index("\\begin{figure}"), text.index("\\end{figure}") + len("\\end{figure}")
    tex.write_text(text[:start] + text[end:], encoding="utf-8")
    result = json.loads(LaTeXContentVerificationTool(working_dir=str(tmp_path)).forward("paper_workspace/final_paper.tex"))
    advice = " | ".join(result["recommendations"])
    assert "0 of the experiment's figures" in advice and "Do not create figures yourself" in advice


# ---- 3. a citation search that did not run -------------------------------------------------------------------------

PAPERS = [{"source": "arxiv", "title": f"Label Smoothing Study {i}", "authors": [f"Author{i} Name"], "year": "2019",
           "abstract": "a", "url": "u", "arxiv_id": f"1906.0262{i}", "venue": "", "doi": ""} for i in range(4)]


class _Response:
    def __init__(self, status=200, payload=None):
        self.status_code, self.text, self._payload = status, "<feed/>", payload or {"data": []}

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests
            raise requests.exceptions.HTTPError(f"{self.status_code}", response=self)

    def json(self):
        return self._payload


def _search_tool(tmp_path, monkeypatch, arxiv, scholar=429):
    """`arxiv`: what each arXiv request does, in order ("timeout" or a list of papers). `scholar`: its HTTP status."""
    import requests
    import freephdlabor.toolkits.writeup.citation_search_tool as module
    tool = module.CitationSearchTool(working_dir=str(tmp_path))
    plan, calls = list(arxiv), {"arxiv": 0, "scholar": 0}

    def get(url, **kwargs):
        if "arxiv" in url:
            calls["arxiv"] += 1
            step = plan.pop(0)
            if step == "timeout":
                raise requests.exceptions.ReadTimeout("HTTPSConnectionPool(host='export.arxiv.org'): Read timed out.")
            tool._parsed = step
            return _Response()
        calls["scholar"] += 1
        return _Response(scholar)

    monkeypatch.setattr(module.requests, "get", get)
    monkeypatch.setattr(module.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(tool, "_parse_arxiv_response", lambda text: [dict(p) for p in tool._parsed])
    return tool, calls


def test_a_search_that_did_not_run_says_so(tmp_path, monkeypatch):
    """The run: arXiv timed out, Semantic Scholar was rate-limited, the result read "found: 0, try another query"."""
    tool, calls = _search_tool(tmp_path, monkeypatch, ["timeout", "timeout"])
    result = json.loads(tool.forward("label smoothing", 4, "both", bib_file="paper_workspace/references.bib"))
    assert calls["arxiv"] == 2                                   # tried once more before giving up
    assert result["found"] == 0 and result["search_failed"] is True
    assert [r.split(":")[0] for r in result["sources_not_reached"]] == ["arXiv", "Semantic Scholar"]
    assert result["note"].startswith("THE SEARCH DID NOT RUN") and "ONCE more with the same search_query" in result["note"]
    assert "Read timed out" in result["note"] and "rate limit" in result["note"]
    assert "Try a shorter or different query" not in result["note"]


def test_a_timeout_is_tried_once_more(tmp_path, monkeypatch):
    tool, calls = _search_tool(tmp_path, monkeypatch, ["timeout", PAPERS])
    result = json.loads(tool.forward("label smoothing", 4, "both", bib_file="paper_workspace/references.bib"))
    assert calls["arxiv"] == 2 and len(result["added_keys"]) == 4
    # arXiv answered; Semantic Scholar did not. The entries were written, and the result still names the source
    assert result["search_failed"] is False and result["sources_not_reached"] == ["Semantic Scholar: rate limit exceeded"]
    assert result["note"].startswith("Entries were written")


def test_arxiv_fills_the_places_semantic_scholar_left_empty(tmp_path, monkeypatch):
    """Before, each source was asked for half: with Semantic Scholar rate-limited a search for 4 papers gave 2."""
    tool, _ = _search_tool(tmp_path, monkeypatch, [PAPERS])
    result = json.loads(tool.forward("label smoothing", 4, "both", bib_file="paper_workspace/references.bib"))
    assert result["found"] == 4 and len(result["added_keys"]) == 4


def test_both_sources_share_the_result_when_both_answer(tmp_path, monkeypatch):
    tool, _ = _search_tool(tmp_path, monkeypatch, [PAPERS], scholar=200)
    scholar = [dict(p, source="semantic_scholar", title=f"Calibration Paper {i}", arxiv_id="") for i, p in enumerate(PAPERS[:2])]
    monkeypatch.setattr(tool, "_parse_semantic_scholar_response", lambda data: scholar)
    result = json.loads(tool.forward("label smoothing", 4, "both"))
    titles = [c["title"] for c in result["citations"]]
    assert titles == ["Label Smoothing Study 0", "Label Smoothing Study 1", "Calibration Paper 0", "Calibration Paper 1"]
    assert "search_failed" not in result


def test_no_papers_is_still_reported_as_no_papers(tmp_path, monkeypatch):
    tool, _ = _search_tool(tmp_path, monkeypatch, [[]], scholar=200)
    result = json.loads(tool.forward("no such topic", 4, "both", bib_file="paper_workspace/references.bib"))
    assert result["found"] == 0 and "search_failed" not in result and result["note"].startswith("Nothing new was added")


def test_resource_agent_is_told_to_repeat_a_failed_search():
    from freephdlabor.prompts.resource_preparation_instructions import RESOURCE_PREPARATION_INSTRUCTIONS
    assert '"search_failed": true' in RESOURCE_PREPARATION_INSTRUCTIONS
    assert "ONCE more with the same `search_query`" in RESOURCE_PREPARATION_INSTRUCTIONS


# ---- 4. the control panel -------------------------------------------------------------------------------------------

def test_step_backups_carry_the_agents_own_name(tmp_path):
    """smolagents sets agent_name to the class name in its constructor; the panel looks for "ideation_agent"."""
    from pathlib import Path
    from freephdlabor.agents.base_research_agent import BaseResearchAgent
    from ui import inspect_run

    class IdeationAgent(BaseResearchAgent):
        pass

    common = dict(workspace_dir=str(tmp_path), tools=[])
    worker = IdeationAgent(model=_Model('x = 1\nprint(x)', 'final_answer("idea")'), agent_name="ideation_agent",
                           name="ideation_agent", description="d", **common)
    manager = BaseResearchAgent(model=_Model('r = ideation_agent(task="Find an idea")\nprint(r)', 'final_answer("done")'),
                                agent_name="manager_agent", managed_agents=[worker], **common)
    assert worker.agent_name == "ideation_agent" and manager.agent_name == "manager_agent"
    manager.run("go")
    backup = tmp_path / "memory_backup" / "full_conversation_backup.jsonl"
    names = [json.loads(line)["agent"] for line in backup.read_text(encoding="utf-8").splitlines()]
    assert sorted(names) == ["ideation_agent", "ideation_agent", "manager_agent", "manager_agent"]
    steps = {a["agent"]: a["steps"] for a in inspect_run.activity(Path(tmp_path), running=False)["agents"]}
    assert steps == {"manager_agent": 2, "ideation_agent": 2}


def test_runs_already_on_disk_are_read_with_agent_names(tmp_path):
    from pathlib import Path
    from ui import inspect_run
    assert inspect_run.agent_label("ResourcePreparationAgent") == "resource_preparation_agent"
    assert inspect_run.agent_label("ManagerAgent") == "manager_agent"
    assert inspect_run.agent_label("writeup_agent") == "writeup_agent" and inspect_run.agent_label(None) is None

    def entry(agent, step, start, code, seconds=5):
        return {"timestamp": start + seconds, "agent": agent, "pid": 7, "step_number": step, "step_type": "ActionStep",
                "data": {"code_action": code, "model_output": "Thought: ok",
                         "timing": {"start_time": start, "end_time": start + seconds}}}

    # in the order a run writes them: a worker's steps, then the manager step that contained them
    rows = [entry("IdeationAgent", 1, 110, "x = 1"), entry("IdeationAgent", 2, 120, 'final_answer("idea")'),
            entry("ManagerAgent", 1, 100, 'ideation_agent(task="Find an idea")', seconds=30),
            entry("ExperimentationAgent", 1, 210, "RunExperimentTool(idea_json=idea)"),
            entry("ManagerAgent", 2, 200, 'experimentation_agent(task="Run it")', seconds=30)]
    (tmp_path / "memory_backup").mkdir()
    (tmp_path / "memory_backup" / "full_conversation_backup.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    activity = inspect_run.activity(Path(tmp_path), running=True)
    assert {a["agent"]: a["steps"] for a in activity["agents"]} == {
        "manager_agent": 2, "ideation_agent": 2, "experimentation_agent": 1}
    first = next(s for s in activity["steps"] if s["agent"] == "manager_agent" and s["step"] == 1)
    assert first["delegations"] == [{"agent": "ideation_agent", "task": "Find an idea"}]
    assert all(s["parent"] == first["key"] for s in activity["steps"] if s["agent"] == "ideation_agent")


def test_panel_finds_the_experiment_results(tmp_path):
    from pathlib import Path
    from ui import inspect_run
    assert inspect_run.deliverables(Path(tmp_path))["experiments"] == []
    exp = make_experiment(tmp_path)
    assert pw.prepare_paper_workspace(str(tmp_path))["ready"]       # links or copies the experiment for the paper
    found = inspect_run.deliverables(Path(tmp_path))["experiments"]
    expected = os.path.relpath(os.path.join(exp, "logs", "0-run", "research_summary.json"), tmp_path).replace("\\", "/")
    assert found == [expected]
