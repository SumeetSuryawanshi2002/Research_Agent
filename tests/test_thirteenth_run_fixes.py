"""Regressions from the thirteenth V100 run (2026-12-21 12:06). Experiment and resource preparation worked; the
paper did not compile and the writeup agent spent 35 minutes on it:

* the generated final_paper.tex defined \\theHalgorithm after the ICML style had loaded the algorithm packages
  ("Command \\theHalgorithm already defined" on every compilation);
* the agent said four times, correctly, that the compilation fails; each answer was refused because there was no
  valid PDF, so it went on recompiling until the loop guard ended it;
* pdflatex leaves a PDF behind even when it stops on errors; that file was validated as "the paper".
"""

import json
import os
import shutil
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import freephdlabor.utils  # noqa: E402,F401  (package import order)
from freephdlabor import paper_workspace as pw  # noqa: E402
from test_twelfth_run_fixes import _Model, make_experiment  # noqa: E402


def _main_document(workspace, with_template=True):
    from freephdlabor.toolkits.writeup.latex_generator_tool import LaTeXGeneratorTool
    if with_template:
        pw.copy_latex_templates(str(workspace))
    tool = LaTeXGeneratorTool(model=None, working_dir=str(workspace))
    return tool._generate_main_document(None, "Title: 'Label Smoothing on CIFAR-10'", "academic", None)


# ---- the template --------------------------------------------------------------------------------------------------

def test_template_follows_the_official_preamble_order(tmp_path):
    """\\theHalgorithm is defined after hyperref and BEFORE icml2024, as in icml2024/example_paper.tex."""
    text = _main_document(tmp_path)
    hyperref = text.index("\\usepackage{hyperref}")
    define = text.index("\\providecommand{\\theHalgorithm}{\\arabic{algorithm}}")
    style = text.index("\\usepackage[accepted]{icml2024}")
    assert hyperref < define < style < text.index("\\begin{document}")
    assert "\\newcommand{\\theHalgorithm}" not in text
    # icml2024.sty loads these itself; loading them again after the definition was the failing order
    assert "\\usepackage{algorithm}" not in text and "\\usepackage{algorithmic}" not in text
    assert text.startswith("\\documentclass{article}") and "\\icmltitle{Label Smoothing on CIFAR-10}" in text

    example = open(os.path.join(ROOT, "freephdlabor", "toolkits", "writeup", "icml2024", "example_paper.tex"),
                   encoding="utf-8").read()
    assert example.index("\\usepackage{hyperref}") < example.index("{\\theHalgorithm}") \
        < example.index("\\usepackage[accepted]{icml2024}")


def test_bibliography_style_matches_the_template(tmp_path):
    """icml2024.sty loads natbib in author-year mode; the numeric 'plain' style stops the compilation."""
    with_template = _main_document(tmp_path / "a")
    assert "\\bibliographystyle{icml2024}" in with_template and "{plain}" not in with_template
    assert os.path.isfile(tmp_path / "a" / "paper_workspace" / "icml2024.bst")
    os.makedirs(tmp_path / "b")
    without = _main_document(tmp_path / "b", with_template=False)
    assert "\\bibliographystyle{plain}" in without and "icml2024" not in without


def test_generated_paper_compiles(tmp_path):
    """The real thing: generate the main document, add small sections and one citation, run pdflatex + bibtex."""
    from freephdlabor.toolkits.writeup.latex_compiler_tool import LaTeXCompilerTool
    compiler = LaTeXCompilerTool(working_dir=str(tmp_path))
    if not compiler._find_pdflatex_path():
        pytest.skip("pdflatex is not installed on this machine")
    paper = tmp_path / "paper_workspace"
    text = _main_document(tmp_path)
    (paper / "final_paper.tex").write_text(text, encoding="utf-8")
    sections = {
        "abstract": "\\begin{abstract}\nWe study label smoothing.\n\\end{abstract}\n",
        "introduction": "\\section{Introduction}\nLabel smoothing is common \\cite{muller2019}.\n",
        "methods": "\\section{Methods}\n\\begin{algorithm}[h]\\caption{Training}\\begin{algorithmic}\\STATE train"
                   "\\end{algorithmic}\\end{algorithm}\nWe train a small CNN, $\\epsilon \\in \\{0, 0.1\\}$.\n",
        "results": "\\section{Results}\n\\begin{tabular}{lr}\\toprule $\\epsilon$ & ECE \\\\ \\midrule 0.1 & 0.02 \\\\"
                   " \\bottomrule\\end{tabular}\n",
        "discussion": "\\section{Discussion}\nCalibration changes.\n",
        "conclusion": "\\section{Conclusion}\nDone.\n",
    }
    for name, body in sections.items():
        (paper / f"{name}.tex").write_text(body, encoding="utf-8")
    (paper / "references.bib").write_text(
        "@misc{muller2019,\n  title = {When Does Label Smoothing Help?},\n  author = {Rafael Muller and Simon "
        "Kornblith and Geoffrey Hinton},\n  year = {2019},\n  note = {arXiv preprint arXiv:1906.02629},\n}\n",
        encoding="utf-8")
    result = compiler._compile_latex_to_pdf(str(paper / "final_paper.tex"))
    log = result.get("raw_latex_log", "") + "\n".join(result.get("errors", []))
    assert "already defined" not in log and "not compatible with author-year" not in log, log[-3000:]
    assert result["success"], log[-3000:]
    assert os.path.getsize(paper / "final_paper.pdf") > 10_000


# ---- the compiler tool ---------------------------------------------------------------------------------------------

def test_failed_compilation_leaves_no_pdf_under_the_papers_name(tmp_path, monkeypatch):
    from freephdlabor.toolkits.writeup.latex_compiler_tool import LaTeXCompilerTool
    paper = tmp_path / "paper_workspace"
    paper.mkdir()
    (paper / "final_paper.tex").write_text("\\documentclass{article}", encoding="utf-8")
    tool = LaTeXCompilerTool(working_dir=str(tmp_path))
    assert tool.last_result is None
    outcome = {"success": False, "error": "LaTeX compilation failed after all attempts", "pdf_path": None,
               "compilation_errors": ["! LaTeX Error: Command \\theHalgorithm already defined.", "e2", "e3", "e4"]}

    def fake_compile(path, *args):
        (paper / "final_paper.pdf").write_text("half a paper", encoding="utf-8")  # what pdflatex leaves behind
        return json.dumps(outcome)

    monkeypatch.setattr(tool, "_compile", fake_compile)
    result = json.loads(tool.forward("paper_workspace/final_paper.tex"))
    assert result["success"] is False and "final_paper.failed_compile.pdf" in result["note"]
    assert not os.path.exists(paper / "final_paper.pdf") and os.path.exists(paper / "final_paper.failed_compile.pdf")
    assert pw.find_paper(str(tmp_path)) == {"tex": "paper_workspace/final_paper.tex"}
    assert tool.last_result == {"success": False, "file": "paper_workspace/final_paper.tex",
                                "errors": outcome["compilation_errors"][:3]}

    outcome.clear()
    outcome.update(success=True, pdf_path=str(paper / "final_paper.pdf"))
    assert json.loads(tool.forward("paper_workspace/final_paper.tex"))["success"] is True
    assert os.path.exists(paper / "final_paper.pdf") and not os.path.exists(paper / "final_paper.failed_compile.pdf")
    assert tool.last_result["success"] is True and tool.last_result["errors"] == []
    # a missing file is a failed compilation too
    monkeypatch.undo()
    assert json.loads(tool.forward("paper_workspace/nothing.tex"))["success"] is False
    assert tool.last_result["success"] is False and "not found" in tool.last_result["errors"][0]


# ---- the writeup agent ---------------------------------------------------------------------------------------------

GIVE_UP = ('final_answer("LaTeX compilation failed due to a persistent error with the \\\\theHalgorithm command. '
           'The issue remains unresolved.")')


def _writeup_agent(tmp_path, monkeypatch, *blocks):
    from freephdlabor.agents.writeup_agent import WriteupAgent
    monkeypatch.chdir(tmp_path)
    model = _Model(*blocks)
    agent = WriteupAgent(model=model, workspace_dir=str(tmp_path), name="writeup_agent", description="d",
                         enable_auto_compaction=False)
    return agent, model


def test_writeup_agent_can_report_a_failed_compilation(tmp_path, monkeypatch):
    """The run's own answer, given three times: refused twice with the reason, then accepted and marked failed."""
    make_experiment(tmp_path)
    agent, model = _writeup_agent(
        tmp_path, monkeypatch,
        'print(latex_compiler_tool(latex_file_path="paper_workspace/final_paper.tex"))',
        GIVE_UP, GIVE_UP, GIVE_UP,
    )
    checks = []

    def no_pdf(final_answer, memory):
        checks.append(final_answer)
        raise ValueError("TERMINATION_BLOCKED: Missing final_paper.pdf. Compile the paper first.")

    monkeypatch.setattr(agent, "_validate_writeup_success_criteria", no_pdf)
    report = agent("Write a comprehensive research paper using the pre-organized resources.")

    assert len(model.prompts) == 4 and len(checks) == 3  # before: refused every time, 15 steps, loop guard
    assert "This was refusal 1 of 2" in model.prompts[2] and "This was refusal 2 of 2" in model.prompts[3]
    assert "Do not blank or delete lines" in model.prompts[2]
    assert "LaTeX compilation failed due to a persistent error" in report
    status = report[report.index("## PAPER STATUS (checked on disk automatically"):]
    assert "Compilation: the last run FAILED. LaTeX file not found" in status
    assert "PDF: final_paper.pdf does not exist" in status
    assert "Quality checks: NOT passed after 3 attempts. Last reason: TERMINATION_BLOCKED: Missing final_paper.pdf" in status
    assert "Verdict: NO COMPILED PAPER. Do not call reviewer_agent or proofreading_agent" in status


def test_writeup_refusals_are_counted_per_delegation_and_success_is_reported(tmp_path, monkeypatch):
    make_experiment(tmp_path)
    agent, model = _writeup_agent(tmp_path, monkeypatch, GIVE_UP, GIVE_UP, GIVE_UP,
                                  'final_answer("too early")', 'final_answer("The paper is compiled.")')
    outcomes = [ValueError("TERMINATION_BLOCKED: Missing final_paper.tex")] * 4 + [True]

    def check(final_answer, memory):
        outcome = outcomes.pop(0)
        if outcome is True:
            return True
        raise outcome

    monkeypatch.setattr(agent, "_validate_writeup_success_criteria", check)
    assert "Verdict: NO COMPILED PAPER" in agent("Write the paper.")
    assert agent._answer_refusals == 3

    # second delegation: the count starts again, so a first premature answer is refused, not waved through
    paper = tmp_path / "paper_workspace"
    (paper / "final_paper.tex").write_text("\\documentclass{article}", encoding="utf-8")
    (paper / "final_paper.pdf").write_text("pdf", encoding="utf-8")
    report = agent("Write the paper.")
    assert "This was refusal 1 of 2" in model.prompts[4]
    assert "The paper is compiled." in report and "Quality checks: passed" in report
    assert "LaTeX source: paper_workspace/final_paper.tex" in report and "PDF: paper_workspace/final_paper.pdf" in report
    assert "Compilation: latex_compiler_tool was not run in this delegation" in report
    assert "Verdict: PAPER READY" in report


def test_a_pdf_that_fails_the_quality_checks_is_reported_as_such(tmp_path, monkeypatch):
    make_experiment(tmp_path)
    agent, model = _writeup_agent(tmp_path, monkeypatch, GIVE_UP, GIVE_UP, GIVE_UP)
    paper = tmp_path / "paper_workspace"
    paper.mkdir()
    (paper / "final_paper.tex").write_text("x", encoding="utf-8")
    (paper / "final_paper.pdf").write_text("x", encoding="utf-8")

    def check(final_answer, memory):
        raise ValueError("TERMINATION_BLOCKED: PDF has critical issues")

    monkeypatch.setattr(agent, "_validate_writeup_success_criteria", check)
    report = agent("Write the paper.")
    # Until the sixteenth run: "A PDF EXISTS BUT DID NOT PASS THE QUALITY CHECKS", which the manager read as the
    # end of the project. A compiled paper with a known defect is still a paper, and it is reviewed.
    assert "Quality checks: NOT passed after 3 attempts. Last reason: TERMINATION_BLOCKED: PDF has critical issues" in report
    assert "Verdict: PAPER COMPILED, WITH THE DEFECTS LISTED ABOVE" in report and "PAPER READY" not in report
    assert "call reviewer_agent next" in report


@pytest.mark.parametrize("module, cls", [("reviewer_agent", "ReviewerAgent"), ("proofreading_agent", "ProofreadingAgent")])
def test_later_stages_need_a_compiled_paper(tmp_path, monkeypatch, module, cls):
    """A .tex that never compiled, with the half-made PDF moved aside, is not a paper."""
    import importlib
    agent_cls = getattr(importlib.import_module(f"freephdlabor.agents.{module}"), cls)
    monkeypatch.chdir(tmp_path)
    paper = tmp_path / "paper_workspace"
    paper.mkdir()
    (paper / "final_paper.tex").write_text("x", encoding="utf-8")
    (paper / "final_paper.failed_compile.pdf").write_text("x", encoding="utf-8")
    model = _Model()
    agent = agent_cls(model=model, workspace_dir=str(tmp_path), name=module, description="d", enable_auto_compaction=False)
    report = agent("Review the paper.")
    assert model.prompts == [] and "NOT STARTED: there is no compiled paper" in report and "PAPER READY" in report
    shutil.copy(paper / "final_paper.failed_compile.pdf", paper / "final_paper.pdf")
    assert agent.before_delegation("Review the paper.", {})[1] is None


def test_manager_is_told_to_believe_the_paper_status():
    from freephdlabor.prompts.manager_instructions import MANAGER_OPERATING_RULES as rules
    assert 'THE PAPER EXISTS ONLY IF THE "PAPER STATUS" BLOCK SAYS SO' in rules
    assert "NO COMPILED PAPER" in rules and "at most ONCE" in rules
