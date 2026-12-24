"""Regressions from the sixteenth V100 run (2026-12-23 14:10). Idea, experiment, bibliography and paper were
produced, the paper compiled at the first attempt, and the run still did not finish:

* one reference in the paper had no target and printed as "??". The writer had been shown five plots and told it
  may refer to any of them; code put four into the paper. pdflatex reports this in its log and still succeeds,
  and nothing read the log;
* the write-up agent's closing check found the mark by asking a vision model about every figure of the PDF
  (eight to nine minutes per check), and refused the paper twice with a message that named neither the mark nor
  its place. The third answer was accepted with "A PDF EXISTS BUT DID NOT PASS THE QUALITY CHECKS", which the
  manager read as the end of the project: no review, no proofreading;
* the review and proofreading stages had never run on the node. Their instructions made a vision-model pass over
  the whole PDF mandatory, and nothing saved a review or protected the compiled paper from a bad edit;
* the abstract said ECE was "decreasing from 0.0426 to 0.0395 and 0.0697";
* the idea contradicted the settings the user had fixed (another network, other values, 100 epochs), because the
  ideation agent passed the idea tool the topic only.
"""

import json
import os
import sys
import types

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import freephdlabor.utils  # noqa: E402,F401  (package import order)
from freephdlabor import paper_workspace as pw  # noqa: E402
from freephdlabor import run_state as rs  # noqa: E402
from freephdlabor.user_task import record_user_task  # noqa: E402
from test_fifteenth_run_fixes import _pdf  # noqa: E402
from test_thirteenth_run_review import BIB, _generator, _paper, _section, _workspace  # noqa: E402
from test_twelfth_run_fixes import _Model, make_experiment  # noqa: E402

LABELS = {"fig:accuracy_vs_epsilon", "fig:ece_vs_epsilon", "tab:results", "sec:results", "sec:methods"}


# ---- 1. a reference without a target --------------------------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    # the run's case: a figure that exists on disk and is not in the paper
    ("As shown in Figure~\\ref{fig:mean_ece_vs_epsilon}, ECE rises.", "As shown in the figure, ECE rises."),
    ("Figure~\\ref{fig:mean_ece_vs_epsilon} shows the means.", "The figure shows the means."),
    # in a list only the missing one goes
    ("See Figures~\\ref{fig:accuracy_vs_epsilon} and~\\ref{fig:nope} for details.",
     "See Figure~\\ref{fig:accuracy_vs_epsilon} for details."),
    ("See Figures~\\ref{fig:a}, \\ref{fig:b} and \\ref{fig:c}.", "See the figures."),
    # a label that differs only in spelling is corrected, not removed
    ("Results are in Table~\\ref{tab:Results} and (Figure~\\ref{fig:ECE-vs-epsilon.png}).",
     "Results are in Table~\\ref{tab:results} and (Figure~\\ref{fig:ece_vs_epsilon})."),
    ("Details in \\ref{accuracy_vs_epsilon}.", "Details in \\ref{fig:accuracy_vs_epsilon}."),
    ("We use Eq.~(\\ref{eq:ece}) here (see Section~\\ref{sec:related}).",
     "We use the equation here (see the corresponding section)."),
    # what is right stays as written
    ("Table~\\ref{tab:results} is fine and Section~\\ref{sec:methods} too.", None),
    ("\\newcommand{\\figref}[1]{Figure~\\ref{#1}}", None),
])
def test_a_reference_without_a_label_becomes_words(text, expected):
    repaired, fixes = pw.repair_references(text, LABELS)
    assert repaired == (text if expected is None else expected)
    assert bool(fixes) is (expected is not None)
    assert "??" not in repaired and "\x00" not in repaired


def test_fixes_name_the_label():
    _, fixes = pw.repair_references("See Figure~\\ref{fig:mean_ece_vs_epsilon} and Table~\\ref{tab:Results}.", LABELS)
    assert fixes == ["\\ref{fig:mean_ece_vs_epsilon}: no such label (it would print as '??'); replaced by words",
                     "\\ref{tab:Results} corrected to the existing label tab:results"]


def test_labels_in_comments_do_not_count():
    assert pw.label_names("\\label{fig:a} % \\label{fig:old}\n\\caption{50\\% of runs}\\label{tab:b}") == {"fig:a", "tab:b"}


def test_citation_keys_are_matched_to_the_bibliography():
    text = "Known \\cite{Muller2019When, nope} and \\citep[p.~3]{guo2017} as in~\\cite{zzz}. \\nocite{*}"
    repaired, fixes = pw.repair_citations(text, ["muller2019when", "guo2017"])
    assert repaired == "Known \\cite{muller2019when} and \\citep[p.~3]{guo2017} as in. \\nocite{*}"
    assert len(fixes) == 3 and "corrected to the key muller2019when" in fixes[0]
    # a bibliography that could not be read must not empty the paper of its citations
    assert pw.repair_citations(text, []) == (text, [])


def test_undefined_names_are_read_from_the_latex_log():
    """pdflatex breaks log lines at 79 characters, here in the middle of the sentence."""
    warning = "LaTeX Warning: Reference `fig:mean_ece_vs_epsilon' on page 3 undefined on input line 12."
    log = (warning[:79] + "\n" + warning[79:] + "\n\n"
           "Package natbib Warning: Citation `leznik2026' on page 1 undefined on input line 5.\n"
           "Package natbib Warning: Citation `leznik2026' on page 2 undefined on input line 9.\n"
           "LaTeX Warning: Label `tab:a' multiply defined.\nLaTeX Warning: There were undefined references.\n")
    assert len(log.splitlines()[0]) == 79 and "undefined" not in log.splitlines()[0][-6:]
    assert pw.undefined_in_latex_log(log) == {"references": ["fig:mean_ece_vs_epsilon"], "citations": ["leznik2026"]}
    assert pw.undefined_in_latex_log("") == {"references": [], "citations": []}


def test_marks_in_the_pdf_are_found_with_page_and_surroundings(tmp_path):
    _pdf(tmp_path / "bad.pdf", "Label smoothing helps [?]. See Figure ?? for the means.")
    marks = pw.pdf_question_marks(str(tmp_path / "bad.pdf"))
    assert [(m["mark"], m["page"]) for m in marks] == [("[?]", 1), ("??", 1)]
    assert "See Figure ?? for the means." in marks[1]["context"]
    _pdf(tmp_path / "good.pdf", "Does smoothing help? Is it stable (see Table 1)? Not always.")
    assert pw.pdf_question_marks(str(tmp_path / "good.pdf")) == []
    (tmp_path / "broken.pdf").write_text("not a pdf", encoding="utf-8")
    assert pw.pdf_question_marks(str(tmp_path / "broken.pdf")) is None
    assert "[page 1]" in pw.pdf_text(str(tmp_path / "good.pdf")) and pw.pdf_text(str(tmp_path / "broken.pdf")) == ""


# ---- 2. the writer is shown the figures that are in the paper -------------------------------------------------------

def _add_figures(tmp_path, exp, names):
    """More plots in the experiment's figures folder (and in its copy, where links are not permitted)."""
    folders = {os.path.join(exp, "figures"),
               os.path.realpath(tmp_path / "paper_workspace" / "experiment_data" / "figures")}
    for folder in folders:
        for name in names:
            with open(os.path.join(folder, name), "w", encoding="utf-8") as fh:
                fh.write("png")


def test_writer_is_shown_exactly_the_figures_that_are_inserted(tmp_path):
    """The run: five plots listed, four inserted, the reference to the fifth printed as '??'."""
    exp = _workspace(tmp_path)
    _add_figures(tmp_path, exp, [f"plot_{i}.png" for i in range(1, 7)])
    facts = pw.paper_facts(str(tmp_path))
    assert len(facts["figures"]) == 7
    labels = [figure["label"] for figure in pw.paper_figures(facts)]
    assert len(labels) == pw.MAX_PAPER_FIGURES == 6 and labels[0] == "fig:accuracy_ece_plot"

    written = ("\\section{Results}\nAccuracy was 0.6841, see Figure~\\ref{fig:plot_1}.\n"
               "\\begin{figure}\n\\includegraphics{figures/own.png}\n\\caption{Mine.}\\label{fig:own}\n\\end{figure}\n"
               "More text.")
    tool = _generator(tmp_path, written)
    out = json.loads(tool.forward("results", "Report the accuracy."))

    prompt = tool.model.prompts[0]
    for label in labels:
        assert f"- label {label}   file experiment_data/figures/" in prompt
    assert "fig:plot_6" not in prompt and "(1 more plot files exist and are not in the paper" in prompt
    assert "Do not write \\begin{figure} or \\includegraphics" in prompt

    text = _section(tmp_path, "results")
    assert text.count("\\begin{figure}") == 6 and "own" not in text and "More text." in text
    assert pw.label_names(text) == set(labels) | {"sec:results"}
    assert out["figures_written_by_the_model_removed"] == 1 and out["figure_labels"] == labels
    # every reference the writer was allowed to make has its target
    assert pw.repair_references(text, pw.label_names(text)) == (text, [])


def test_an_unclosed_figure_does_not_swallow_the_section():
    text, removed = pw.strip_figures("Text.\n\\begin{figure}[t]\n\\includegraphics{c.png}\n\\caption{Cut off")
    assert text == "Text.\n" and removed == 1
    assert pw.strip_figures("A \\includegraphics[width=1in]{b.png} B") == ("A  B", 1)


# ---- 3. a direction claim is checked against its own numbers --------------------------------------------------------

@pytest.mark.parametrize("text, contradicted", [
    ("We find mean ECE decreasing from 0.0426 to 0.0395 and 0.0697 for larger values.", ["0.0697 is larger than 0.0426"]),
    ("ECE rose from 0.0426 to 0.0395.", ["0.0395 is smaller than 0.0426"]),
    ("Accuracy drops from 59.3\\% to 60.1\\%.", ["60.1 is larger than 59.3"]),
    ("Accuracy increased from 0.5596 to 0.5727.", []),
    ("Mean ECE falls from 0.0426 to 0.0395.", []),
    ("We reduced the learning rate from 0.01 to 0.001 and 3 seeds were used.", []),   # 3 is not a third value
    ("Calibration improved from 0.05 to 0.04.", []),                                   # 'improved' has no direction
    ("Epsilon was varied from 0.0 to 0.2.", []),
])
def test_direction_claims_are_compared_with_their_numbers(text, contradicted):
    found = pw.direction_contradictions(text)
    assert len(found) == len(contradicted)
    for claim, reason in zip(found, contradicted):
        assert claim.endswith(reason)


def test_a_contradicted_direction_is_rewritten_once_then_reported(tmp_path):
    _workspace(tmp_path)
    wrong = "\\section{Results}\nECE decreases from 0.012071 to 0.191986 as smoothing grows."
    tool = _generator(tmp_path, wrong, wrong)
    out = json.loads(tool.forward("results", "Report the calibration error."))
    assert len(tool.model.prompts) == 2
    assert "8. DIRECTION." in tool.model.prompts[0]
    assert "REJECTED" in tool.model.prompts[1] and "0.191986 is larger than 0.012071" in tool.model.prompts[1]
    assert len(out["direction_claims_contradicted_by_their_own_numbers"]) == 1
    assert "replace_text" in out["action_required_for_directions"]
    assert pw.paper_direction_check(str(tmp_path)) == {"results.tex": out["direction_claims_contradicted_by_their_own_numbers"]}

    tool = _generator(tmp_path, wrong, "\\section{Results}\nECE rises from 0.012071 to 0.191986 as smoothing grows.")
    out = json.loads(tool.forward("results", "Report the calibration error."))
    assert "direction_claims_contradicted_by_their_own_numbers" not in out
    assert pw.paper_direction_check(str(tmp_path)) == {}


# ---- 4. the compiler repairs what would print as "?" -----------------------------------------------------------------

RESULTS_TEX = (
    "\\section{Results}\\label{sec:results}\n"
    "Accuracy is in Figure~\\ref{fig:accuracy_ece_plot} and Figure~\\ref{fig:mean_ece_vs_epsilon}.\n"
    "Known \\cite{muller2019when, he2016deep} and \\citep{Muller2019When}.\n"
    "\\begin{figure}[t]\n\\centering\n\\includegraphics[width=\\linewidth]{plot.png}\n"
    "\\caption{Accuracy.}\n\\label{fig:accuracy_ece_plot}\n\\end{figure}\n"
)


BIB2 = BIB + ("@article{guo2017calibration,\n title={On Calibration of Modern Neural Networks},\n author={Guo},\n"
              " year={2017}\n}\n")
TWO_CITATIONS = ("\\section{Results}\\label{sec:results}\n"
                 "Calibration \\cite{guo2017calibration} was studied before \\cite{muller2019when}.\n")


def _latex_paper(tmp_path, results=RESULTS_TEX, bibliography=True):
    paper = tmp_path / "paper_workspace"
    paper.mkdir()
    (paper / "final_paper.tex").write_text(
        "\\documentclass{article}\n\\begin{document}\n\\input{results}\n"
        + ("\\bibliographystyle{plain}\n\\bibliography{references}\n" if bibliography else "")
        + "\\end{document}\n", encoding="utf-8")
    (paper / "results.tex").write_text(results, encoding="utf-8")
    (paper / "plot.png").write_text("png", encoding="utf-8")
    (paper / "references.bib").write_text(BIB, encoding="utf-8")
    return paper


def _compiler(tmp_path, monkeypatch, logs=(), fails_on=()):
    """The compiler tool with pdflatex replaced: each run writes a PDF and the next of `logs` as final_paper.log."""
    from freephdlabor.toolkits.writeup.latex_compiler_tool import LaTeXCompilerTool
    tool = LaTeXCompilerTool(working_dir=str(tmp_path))
    logs, seen = list(logs), []

    def pdflatex(path):
        folder = os.path.dirname(path)
        seen.append(open(os.path.join(folder, "results.tex"), encoding="utf-8").read())
        with open(os.path.join(folder, "final_paper.pdf"), "wb") as fh:
            fh.write(b"%PDF-1.5")
        with open(os.path.join(folder, "final_paper.log"), "w", encoding="utf-8") as fh:
            fh.write(logs.pop(0) if logs else "")
        if len(seen) in fails_on:
            return {"success": False, "pdf_path": None, "errors": ["! Undefined control sequence."], "log": ["Step 1"],
                    "raw_latex_log": "! Undefined control sequence.\nl.3 \\oops"}
        return {"success": True, "pdf_path": os.path.join(folder, "final_paper.pdf"), "errors": [], "log": ["Step 1"]}

    monkeypatch.setattr(tool, "_compile_latex_to_pdf", pdflatex)
    monkeypatch.setattr(tool, "_auto_fix_common_errors", lambda *args, **kwargs: False)
    return tool, seen


def test_references_and_citations_are_repaired_before_compiling(tmp_path, monkeypatch):
    paper = _latex_paper(tmp_path)
    tool, seen = _compiler(tmp_path, monkeypatch)
    result = json.loads(tool.forward("paper_workspace/final_paper.tex"))

    assert result["success"] and len(seen) == 1
    text = (paper / "results.tex").read_text(encoding="utf-8")
    assert seen[0] == text                                           # pdflatex read the repaired source
    assert "Figure~\\ref{fig:accuracy_ece_plot} and the figure." in text
    assert "Known \\cite{muller2019when} and \\citep{muller2019when}." in text
    fixes = "\n".join(result["fixes_applied"])
    assert "results.tex: \\ref{fig:mean_ece_vs_epsilon}: no such label (it would print as '??'); replaced by words" in fixes
    assert "results.tex: \\cite{he2016deep}: no such entry in the bibliography" in fixes
    assert "corrected to the key muller2019when" in fixes
    assert "undefined_references" not in result and "undefined_citations" not in result and tool.last_undefined == []
    # the version that compiled is kept, sources and PDF
    kept = paper / pw.LAST_COMPILED_DIR
    assert sorted(os.listdir(kept)) == ["final_paper.log", "final_paper.pdf", "final_paper.tex", "references.bib",
                                        "results.tex"]
    assert (kept / "results.tex").read_text(encoding="utf-8") == text


def test_what_pdflatex_reports_as_undefined_is_removed_by_name(tmp_path, monkeypatch):
    """The key is in references.bib, so the source looks right; BibTeX rejected the entry."""
    warning = ("Package natbib Warning: Citation `muller2019when' on page 1 undefined on input line 3.\n\n"
               "LaTeX Warning: There were undefined references.\n")
    paper = _latex_paper(tmp_path, results=TWO_CITATIONS)
    (paper / "references.bib").write_text(BIB2, encoding="utf-8")
    tool, seen = _compiler(tmp_path, monkeypatch, logs=[warning, ""])
    result = json.loads(tool.forward("paper_workspace/final_paper.tex"))
    assert result["success"] and len(seen) == 2
    assert "muller2019when" in seen[0] and "muller2019when" not in seen[1]
    assert any("BibTeX produced no entry for this key" in fix for fix in result["fixes_applied"])
    assert "undefined_citations" not in result and "note" not in result and "no_citation_resolved" not in result
    assert (paper / "results.tex").read_text(encoding="utf-8") == (
        "\\section{Results}\\label{sec:results}\nCalibration \\cite{guo2017calibration} was studied before.\n")


def test_what_cannot_be_repaired_is_named(tmp_path, monkeypatch):
    warning = "LaTeX Warning: Reference `sec:ghost' on page 2 undefined on input line 40.\n"
    _latex_paper(tmp_path, results="\\section{Results}\\label{sec:results}\nNothing refers to it here.\n")
    tool, seen = _compiler(tmp_path, monkeypatch, logs=[warning, warning])
    result = json.loads(tool.forward("paper_workspace/final_paper.tex"))
    assert result["success"] and len(seen) == 1
    assert result["undefined_references"] == ["sec:ghost"] and tool.last_undefined == ["sec:ghost"]
    assert "search_keyword" in result["note"]


def test_a_repair_that_does_not_compile_is_undone(tmp_path, monkeypatch):
    warning = "Package natbib Warning: Citation `muller2019when' on page 1 undefined on input line 3.\n"
    source = TWO_CITATIONS
    paper = _latex_paper(tmp_path, results=source)
    (paper / "references.bib").write_text(BIB2, encoding="utf-8")
    tool, seen = _compiler(tmp_path, monkeypatch, logs=[warning, "", warning], fails_on=(2,))
    result = json.loads(tool.forward("paper_workspace/final_paper.tex"))
    assert result["success"] and len(seen) == 3 and seen[2] == source
    assert (paper / "results.tex").read_text(encoding="utf-8") == source
    assert result["undefined_citations"] == ["muller2019when"]
    assert not any("BibTeX produced no entry" in fix for fix in result["fixes_applied"])
    assert os.path.isfile(paper / "final_paper.pdf")


def test_a_failed_compilation_names_the_kept_version(tmp_path, monkeypatch):
    paper = _latex_paper(tmp_path, results="\\section{Results}\\label{sec:results}\nFine.\n")
    tool, seen = _compiler(tmp_path, monkeypatch, fails_on=(2,))
    assert json.loads(tool.forward("paper_workspace/final_paper.tex"))["success"]
    (paper / "results.tex").write_text("\\section{Results}\\label{sec:results}\nFine. \\oops\n", encoding="utf-8")
    result = json.loads(tool.forward("paper_workspace/final_paper.tex"))
    assert result["success"] is False and not os.path.exists(paper / "final_paper.pdf")
    assert "The last version that compiled is kept in .last_compiled/" in result["note"]
    (paper / "final_paper.log").write_text("LaTeX Warning: Reference `sec:x' on page 1 undefined on input line 2.\n",
                                           encoding="utf-8")       # what a failed first pass leaves behind
    assert pw.restore_compiled_version(str(tmp_path)) == ["final_paper.log", "final_paper.pdf", "final_paper.tex",
                                                          "references.bib", "results.tex"]
    assert (paper / "final_paper.log").read_text(encoding="utf-8") == ""      # the log of the version put back
    assert "\\oops" not in (paper / "results.tex").read_text(encoding="utf-8") and os.path.isfile(paper / "final_paper.pdf")


def test_kept_copies_are_not_shown_to_the_agents(tmp_path, monkeypatch):
    """An agent that finds results.tex twice edits the wrong one: the kept copy is what gets put back."""
    from freephdlabor.toolkits.general_tools.file_editing.file_editing_tools import ListDir, SearchKeyword
    paper = _latex_paper(tmp_path, results="\\section{Results}\\label{sec:results}\nFine words.\n")
    tool, _ = _compiler(tmp_path, monkeypatch)
    assert json.loads(tool.forward("paper_workspace/final_paper.tex"))["success"]
    assert os.path.isfile(paper / pw.LAST_COMPILED_DIR / "results.tex")
    listed = ListDir(working_dir=str(tmp_path)).forward("paper_workspace").split("\n")
    assert "results.tex" in listed and pw.LAST_COMPILED_DIR not in listed
    found = SearchKeyword(working_dir=str(tmp_path)).forward("paper_workspace", "Fine words", 0)
    assert "results.tex" in found and pw.LAST_COMPILED_DIR not in found and found.count("Fine words") == 1


def test_references_get_a_second_pass_when_there_is_no_bibliography(tmp_path, monkeypatch):
    """One pass only writes the labels down: every \\ref of such a paper printed as '??'."""
    import freephdlabor.toolkits.writeup.latex_compiler_tool as compiler_module
    paper = _latex_paper(tmp_path, results="\\section{Results}\\label{sec:results}\nSee Section~\\ref{sec:results}.\n",
                         bibliography=False)
    tool = compiler_module.LaTeXCompilerTool(working_dir=str(tmp_path))
    runs = []

    def run(command, **kwargs):
        runs.append((os.path.basename(command[0]), kwargs["env"].get("max_print_line")))
        with open(paper / "final_paper.pdf", "wb") as fh:
            fh.write(b"%PDF-1.5")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.delenv("max_print_line", raising=False)
    monkeypatch.setattr(compiler_module.subprocess, "run", run)
    monkeypatch.setattr(tool, "_find_pdflatex_path", lambda: os.path.join(str(tmp_path), "pdflatex"))
    monkeypatch.setattr(tool, "_find_bibtex_path", lambda: None)
    result = tool._compile_latex_to_pdf(str(paper / "final_paper.tex"))
    assert result["success"] and runs == [("pdflatex", "1000"), ("pdflatex", "1000")]


def test_a_compilation_does_not_read_what_a_failed_one_left_behind(tmp_path, monkeypatch):
    """pdflatex stopped inside final_paper.bbl (a "&" in a title). references.bib is corrected, by the agent or
    by code, and the paper compiled again: the first pass reads the old .bbl and stops at the same place, before
    BibTeX has run. The correction could never take effect."""
    import freephdlabor.toolkits.writeup.latex_compiler_tool as compiler_module
    paper = _latex_paper(tmp_path, results="\\section{Results}\\label{sec:results}\nKnown \\cite{muller2019when}.\n")
    for name, text in (("final_paper.bbl", "\\bibitem{x} Vision & Language"), ("final_paper.aux", "\\newlabel{cut"),
                       ("final_paper.out", "\\BOOKMARK [1][-]{sec"), ("final_paper.log", "the log of the failed run")):
        (paper / name).write_text(text, encoding="utf-8")
    tool = compiler_module.LaTeXCompilerTool(working_dir=str(tmp_path))
    seen = []

    def run(command, **kwargs):
        program = os.path.basename(command[0])
        seen.append((program, sorted(name for name in os.listdir(paper) if name.endswith((".bbl", ".aux", ".out")))))
        if program == "bibtex":
            (paper / "final_paper.bbl").write_text("\\bibitem{muller2019when} Muller.", encoding="utf-8")
        else:
            (paper / "final_paper.aux").write_text("\\relax", encoding="utf-8")
            (paper / "final_paper.pdf").write_bytes(b"%PDF-1.5")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(compiler_module.subprocess, "run", run)
    monkeypatch.setattr(tool, "_find_pdflatex_path", lambda: os.path.join(str(tmp_path), "pdflatex"))
    monkeypatch.setattr(tool, "_find_bibtex_path", lambda: os.path.join(str(tmp_path), "bibtex"))
    assert tool._compile_latex_to_pdf(str(paper / "final_paper.tex"))["success"]
    assert seen == [("pdflatex", []), ("bibtex", ["final_paper.aux"]),
                    ("pdflatex", ["final_paper.aux", "final_paper.bbl"]),
                    ("pdflatex", ["final_paper.aux", "final_paper.bbl"])]
    assert (paper / "final_paper.bbl").read_text(encoding="utf-8") == "\\bibitem{muller2019when} Muller."
    # without BibTeX on the machine the .bbl that is there is the only bibliography: it stays
    (paper / "final_paper.bbl").write_text("kept", encoding="utf-8")
    monkeypatch.setattr(tool, "_find_bibtex_path", lambda: None)
    del seen[:]
    assert tool._compile_latex_to_pdf(str(paper / "final_paper.tex"))["success"]
    assert seen[0] == ("pdflatex", ["final_paper.bbl"]) and (paper / "final_paper.bbl").read_text(encoding="utf-8") == "kept"


def _real_compiler(tmp_path):
    from freephdlabor.toolkits.writeup.latex_compiler_tool import LaTeXCompilerTool
    tool = LaTeXCompilerTool(working_dir=str(tmp_path))
    if not tool._find_pdflatex_path():
        pytest.skip("pdflatex is not installed on this machine")
    return tool


def _compile_log(paper):
    path = paper / "final_paper.compile_log.txt"
    return path.read_text(encoding="utf-8", errors="replace")[-3000:] if path.exists() else "(no compile log)"


def test_real_pdflatex_leaves_no_question_marks(tmp_path):
    """With the real programs: a reference without a label, a key that is not in the bibliography, and a key
    that is in the file and that BibTeX never reads (an unclosed brace in the entry before it swallows it)."""
    tool = _real_compiler(tmp_path)
    paper = _latex_paper(tmp_path, results=(
        "\\section{Results}\\label{sec:results}\n"
        "Accuracy is in Table~\\ref{tab:results} and in Figure~\\ref{fig:missing}.\n"
        "It is known \\cite{muller2019when}, it is not listed \\cite{nokey2020}, and it is lost \\cite{swallowed2020}.\n"
        "\\begin{table}[t]\n\\centering\n\\caption{Results.}\\label{tab:results}\n"
        "\\begin{tabular}{lr}\nepsilon & ECE \\\\\n0.1 & 0.02 \\\\\n\\end{tabular}\n\\end{table}\n"))
    (paper / "references.bib").write_text(
        "@article{muller2019when,\n  title = {When Does Label Smoothing Help?},\n"
        "  author = {Rafael Muller and Simon Kornblith and Geoffrey Hinton},\n  journal = {NeurIPS},\n  year = {2019}\n}\n\n"
        "@article{first2019,\n  title = {An unclosed {{brace},\n  year = {2019}\n}\n\n"
        "@article{swallowed2020,\n  title = {A real title},\n  author = {Some Author},\n  journal = {A Journal},\n"
        "  year = {2020}\n}\n", encoding="utf-8")

    result = json.loads(tool.forward("paper_workspace/final_paper.tex"))
    assert result["success"], _compile_log(paper)
    fixes = "\n".join(result["fixes_applied"])
    assert "\\ref{fig:missing}: no such label" in fixes, fixes
    assert "\\cite{nokey2020}: no such entry in the bibliography" in fixes, fixes
    assert "\\cite{swallowed2020}: BibTeX produced no entry for this key" in fixes, fixes + "\n" + _compile_log(paper)
    text = (paper / "results.tex").read_text(encoding="utf-8")
    assert "fig:missing" not in text and "nokey2020" not in text and "swallowed2020" not in text
    assert "Table~\\ref{tab:results}" in text and "\\cite{muller2019when}" in text
    assert "undefined_references" not in result and "undefined_citations" not in result
    log = (paper / "final_paper.log").read_text(encoding="utf-8", errors="replace")
    assert pw.undefined_in_latex_log(log) == {"references": [], "citations": []}
    assert os.path.getsize(paper / pw.LAST_COMPILED_DIR / "final_paper.pdf") > 5_000
    marks = pw.pdf_question_marks(str(paper / "final_paper.pdf"))
    if marks is not None:                      # PyMuPDF is installed
        assert marks == [] and "Table 1" in pw.pdf_text(str(paper / "final_paper.pdf"))


def test_real_pdflatex_resolves_references_without_a_bibliography(tmp_path):
    tool = _real_compiler(tmp_path)
    paper = _latex_paper(tmp_path, bibliography=False,
                         results="\\section{Results}\\label{sec:results}\nThis is Section~\\ref{sec:results}.\n")
    result = json.loads(tool.forward("paper_workspace/final_paper.tex"))
    assert result["success"], _compile_log(paper)
    log = (paper / "final_paper.log").read_text(encoding="utf-8", errors="replace")
    assert pw.undefined_in_latex_log(log) == {"references": [], "citations": []}, log[-2000:]
    marks = pw.pdf_question_marks(str(paper / "final_paper.pdf"))
    if marks is not None:
        assert marks == [] and "This is Section 1." in pw.pdf_text(str(paper / "final_paper.pdf"))


# ---- 5. the write-up agent's closing check ---------------------------------------------------------------------------

GIVE_UP = 'final_answer("The compilation failed after my last edit to results.tex and I could not repair it.")'


def _writeup_agent(tmp_path, monkeypatch, *blocks):
    from freephdlabor.agents.writeup_agent import WriteupAgent
    monkeypatch.chdir(tmp_path)
    model = _Model(*blocks)
    agent = WriteupAgent(model=model, workspace_dir=str(tmp_path), name="writeup_agent", description="d",
                         enable_auto_compaction=False)
    return agent, model


def test_writeup_agent_has_no_vision_model_tool(tmp_path, monkeypatch):
    agent, _ = _writeup_agent(tmp_path, monkeypatch)
    assert "vlm_document_analysis_tool" not in agent.tools and "latex_compiler_tool" in agent.tools
    assert "vlm_document_analysis_tool" not in agent.prompt_templates["system_prompt"]
    # the tool the compiler's advice names, and the instructions that use it
    assert "replace_text" in agent.tools and "modify_file" in agent.tools
    prompt = agent.prompt_templates["system_prompt"]
    assert "replace_text(filename, old_text, new_text)" in prompt and "with `modify_file`" not in prompt


def test_a_paper_with_a_known_defect_goes_on_to_review(tmp_path, monkeypatch):
    """The run's state: compiled, one '??' in the PDF, and a direction claim that its numbers contradict."""
    _paper(tmp_path, "Accuracy was 0.6841.")
    paper = tmp_path / "paper_workspace"
    with open(paper / "abstract.tex", "a", encoding="utf-8") as fh:
        fh.write("\nECE decreases from 0.012071 to 0.191986.\n")
    _pdf(paper / "final_paper.pdf", "Label smoothing and calibration. See Figure ?? for the means.")
    (paper / "final_paper.log").write_text(
        "LaTeX Warning: Reference `fig:mean_ece_vs_epsilon' on page 1 undefined on input line 12.\n", encoding="utf-8")
    agent, model = _writeup_agent(tmp_path, monkeypatch, 'final_answer("The paper is compiled.")')
    report = agent("Write the paper.")

    assert len(model.prompts) == 1                                    # accepted at once: nothing to refuse
    status = report[report.index("## PAPER STATUS"):]
    assert "Quality checks: passed" in status
    assert "References and citations: 1 printed without a target in the PDF: ?? on page 1" in status
    assert "Named as undefined by pdflatex: \\ref{fig:mean_ece_vs_epsilon}" in status
    assert "Claims that their own numbers contradict: abstract.tex:" in status and "0.191986 is larger" in status
    assert status.rstrip().splitlines()[-1].startswith("- Verdict: PAPER COMPILED, WITH THE DEFECTS LISTED ABOVE.")
    assert "call reviewer_agent next" in status and "Do not call writeup_agent again" in status
    assert "NO COMPILED PAPER" not in status and "PAPER READY" not in status


def test_the_version_that_compiled_is_put_back(tmp_path, monkeypatch):
    _paper(tmp_path, "Accuracy was 0.6841.")
    paper = tmp_path / "paper_workspace"
    _pdf(paper / "final_paper.pdf", "Label smoothing and calibration. Accuracy was 0.6841.")
    good = (paper / "results.tex").read_text(encoding="utf-8")
    assert pw.keep_compiled_version(str(paper / "final_paper.tex"))
    # a later edit breaks the paper, and the failed compilation moves the PDF aside
    (paper / "results.tex").write_text(good + "\n\\begin{table}\n", encoding="utf-8")
    os.replace(paper / "final_paper.pdf", paper / "final_paper.failed_compile.pdf")

    agent, model = _writeup_agent(tmp_path, monkeypatch, GIVE_UP, GIVE_UP, GIVE_UP)
    report = agent("Write the paper.")
    assert "An earlier version of this paper did compile and is kept" in model.prompts[1]
    assert (paper / "results.tex").read_text(encoding="utf-8") == good
    assert pw.pdf_question_marks(str(paper / "final_paper.pdf")) == []
    status = report[report.index("## PAPER STATUS"):]
    assert "Restored by code" in status and "PDF: paper_workspace/final_paper.pdf" in status
    assert "Verdict: PAPER COMPILED, WITH THE DEFECTS LISTED ABOVE" in status
    # without a kept version there is nothing to put back, and the verdict says so
    agent, model = _writeup_agent(tmp_path, monkeypatch, GIVE_UP, GIVE_UP, GIVE_UP)
    os.remove(paper / "final_paper.pdf")
    import shutil
    shutil.rmtree(paper / pw.LAST_COMPILED_DIR)
    assert "Verdict: NO COMPILED PAPER" in agent("Write the paper.")


# ---- 6. the review ---------------------------------------------------------------------------------------------------

REVIEW = (
    "Summary: The paper trains a small CNN on CIFAR-10 with four label smoothing values and two seeds, and reports "
    "test accuracy and expected calibration error for all eight runs. " + "It lists every run in one table. " * 8 + "\n"
    "Strengths: Every run is in the table; the setup is stated.\n"
    "Weaknesses: The abstract says ECE falls, while the table shows it rising for one seed.\n"
    "Questions: Why two seeds only?\nLimitations: Stated in the discussion.\nEthical concerns: None\n"
    "Soundness: 2\nPresentation: 3\nContribution: 2\nOverall: 4\nConfidence: 4\nDecision: Reject"
)


def _reviewer(tmp_path, monkeypatch, *blocks):
    from freephdlabor.agents.reviewer_agent import ReviewerAgent
    monkeypatch.chdir(tmp_path)
    model = _Model(*blocks)
    agent = ReviewerAgent(model=model, workspace_dir=str(tmp_path), name="reviewer_agent", description="d",
                          enable_auto_compaction=False)
    return agent, model


def _compiled_paper(tmp_path, pdf_text="Label smoothing and calibration. Accuracy was 0.6841."):
    _paper(tmp_path, "Accuracy was 0.6841.")
    _pdf(tmp_path / "paper_workspace" / "final_paper.pdf", pdf_text)
    return tmp_path / "paper_workspace"


@pytest.mark.parametrize("text, scores", [
    ("Soundness: 2 (fair)\nPresentation: 3\nContribution: 2\nOverall: 4\nConfidence: 3",
     {"soundness": 2, "presentation": 3, "contribution": 2, "overall": 4, "confidence": 3}),
    ("**Overall score**: 4/10", {"overall": 4}),
    ("8. Overall (1-10): 6", {"overall": 6}),
    ("### Overall\n3", {"overall": 3}),
    ("{'Summary': 'x', 'Overall': 5, 'Confidence': 3}", {"overall": 5, "confidence": 3}),
    ("Overall: the paper is fine.\nOverall: 5: borderline accept", {"overall": 5}),
    ("Overall, the paper has 3 problems. Overall: 12. Overall: 4.5", {}),
])
def test_scores_are_read_from_a_review(text, scores):
    assert rs.review_scores(text) == scores


def test_what_counts_as_a_review():
    assert rs.review_problem(REVIEW) is None
    assert "must be the review itself" in rs.review_problem("The review has been saved to review_report.md.")
    assert "no overall score" in rs.review_problem(REVIEW.replace("Overall: 4\n", ""))
    assert rs.review_text({"Summary": "s", "Overall": 4}) == "Summary: s\n\nOverall: 4"


def test_reviewer_is_given_the_paper_and_the_review_is_saved(tmp_path, monkeypatch):
    _compiled_paper(tmp_path, "Label smoothing and calibration. See Figure ?? for the means.")
    record_user_task(str(tmp_path), "Does label smoothing help a small CNN? Random seeds: 0 and 1 for every epsilon.")
    agent, model = _reviewer(tmp_path, monkeypatch, 'final_answer("""' + REVIEW + '""")')
    report = agent("Review the paper.")

    task = model.prompts[0]
    assert "## PAPER TEXT (read from the PDF by code; this is the paper you review)" in task
    assert "See Figure ?? for the means." in task
    assert "## WHAT THE EXPERIMENT PRINTED" in task and "0.00 0 0.6841 0.012071" in task
    assert "## WHAT THE USER ASKED FOR" in task and "Random seeds: 0 and 1 for every epsilon." in task
    assert "## FIGURES IN THE PAPER" in task and "accuracy_ece_plot.png" in task
    assert "## DEFECTS FOUND BY CODE IN THE PAPER" in task and "The PDF prints ?? on page 1" in task
    assert len(model.prompts) == 1                                    # one model call; no tool was needed
    # the wrapper around the task asks for the review, not for smolagents' three-part report
    assert "Your final answer is the review itself" in task and "Task outcome (short version)" not in task

    saved = (tmp_path / "reviewer_agent" / "review_report.md").read_text(encoding="utf-8")
    assert "Weaknesses: The abstract says ECE falls" in saved and "Overall: 4" in saved
    status = report[report.index("## REVIEW STATUS"):]
    assert "Review saved: reviewer_agent/review_report.md" in status and "Overall score: 4 of 10" in status
    assert "Other scores: soundness 2, presentation 3, contribution 2, confidence 4" in status
    assert "call proofreading_agent ONCE" in status and "Do not send the paper back" in status
    state = rs.run_state(str(tmp_path))
    assert state["review"] == rs.REVIEW_FILE and state["review_score"] == 4 and state["next"] == "proofreading_agent"


def test_a_note_about_a_review_is_refused_then_reported(tmp_path, monkeypatch):
    _compiled_paper(tmp_path)
    notes = ['final_answer("The review has been completed and saved to review_report.md.")'] * 3
    later = ['final_answer("I have reviewed the paper; see the report file for the scores.")'] * 3
    agent, model = _reviewer(tmp_path, monkeypatch, *notes, *later)
    report = agent("Review the paper.")
    assert len(model.prompts) == 3
    assert "It must be the review itself" in model.prompts[1] and "This was refusal 2 of 2" in model.prompts[2]
    assert not os.path.exists(tmp_path / rs.REVIEW_FILE)
    assert "Review: NOT written" in report and "call reviewer_agent ONCE more" in report
    assert rs.run_state(str(tmp_path))["next"] == "reviewer_agent"
    # the second failure does not ask for a third call
    report = agent("Review the paper. Your final answer must be the complete review.")
    assert "Review: NOT written" in report and "do not call reviewer_agent again. Go on to proofreading_agent" in report


def test_a_review_given_at_the_step_limit_is_saved_too(tmp_path, monkeypatch):
    """When the step limit is reached smolagents asks for a final answer without running the checks."""
    _compiled_paper(tmp_path)
    agent, _ = _reviewer(tmp_path, monkeypatch)
    agent.before_delegation("Review the paper.", {})
    agent.last_answer = REVIEW.replace("Overall: 4\n", "")
    status = agent.after_delegation("Here is the final answer.")
    assert "Review saved: reviewer_agent/review_report.md" in status and "Overall score: not stated in the review" in status


def test_reviewer_reads_and_does_not_write(tmp_path, monkeypatch):
    agent, _ = _reviewer(tmp_path, monkeypatch)
    assert set(agent.tools) == {"see_file", "list_dir", "search_keyword", "final_answer"}
    from freephdlabor.prompts.proofreading_instructions import PROOFREADING_INSTRUCTIONS
    from freephdlabor.prompts.reviewer_instructions import REVIEWER_INSTRUCTIONS
    from freephdlabor.prompts.writeup_instructions import WRITEUP_INSTRUCTIONS
    for text in (REVIEWER_INSTRUCTIONS, PROOFREADING_INSTRUCTIONS, WRITEUP_INSTRUCTIONS):
        assert "GPT-4V" not in text and "pdf_validation" not in text and "VLMDocumentAnalysisTool" not in text
    assert "Overall: 4" in REVIEWER_INSTRUCTIONS and "The final answer is the review itself" in REVIEWER_INSTRUCTIONS
    assert "Never" in PROOFREADING_INSTRUCTIONS and "change a number" in PROOFREADING_INSTRUCTIONS


# ---- 7. proofreading cannot cost the paper --------------------------------------------------------------------------

EDIT = ('print(replace_text(filename="paper_workspace/conclusion.tex", old_text="Done.", '
        'new_text="Done, as the table shows."))')


def _proofreader(tmp_path, monkeypatch, *blocks, compiles=True, fixes=()):
    from freephdlabor.agents.proofreading_agent import ProofreadingAgent
    monkeypatch.chdir(tmp_path)
    model = _Model(*blocks)
    agent = ProofreadingAgent(model=model, workspace_dir=str(tmp_path), name="proofreading_agent", description="d",
                              enable_auto_compaction=False)
    compiled = []

    def compile_paper(path, *args):
        compiled.append(path)
        pdf = tmp_path / "paper_workspace" / "final_paper.pdf"
        if compiles:
            _pdf(pdf, "Label smoothing and calibration. A clean paper.", with_image=False)
            return json.dumps({"success": True, "pdf_path": str(pdf), "fixes_applied": list(fixes)})
        pdf.write_text("half a paper", encoding="utf-8")
        return json.dumps({"success": False, "error": "LaTeX compilation failed after all attempts", "pdf_path": None,
                           "compilation_errors": ["! Undefined control sequence."]})

    monkeypatch.setattr(agent._compile_tool, "_compile", compile_paper)
    return agent, model, compiled


def test_corrections_are_compiled_by_code_and_reported(tmp_path, monkeypatch):
    paper = _compiled_paper(tmp_path)
    os.makedirs(tmp_path / "reviewer_agent")
    (tmp_path / rs.REVIEW_FILE).write_text(REVIEW, encoding="utf-8")
    before = (paper / "conclusion.tex").read_text(encoding="utf-8")
    agent, model, compiled = _proofreader(
        tmp_path, monkeypatch, EDIT, 'final_answer("conclusion.tex line 1: added a missing word.")')
    report = agent("Proofread the paper.")

    task = model.prompts[0]
    files = task[task.index("## LATEX FILES TO PROOFREAD (in reading order)"):]
    assert files.index("paper_workspace/abstract.tex") < files.index("paper_workspace/results.tex") \
        < files.index("paper_workspace/conclusion.tex")
    assert "## MARKS IN THE PDF" in task and "none: no reference or citation is printed" in task
    assert "kept by code" in task

    assert compiled == ["paper_workspace/final_paper.tex"]             # the agent did not compile; code did
    after = (paper / "conclusion.tex").read_text(encoding="utf-8")
    assert after != before and after.replace("Done, as the table shows.", "Done.") == before   # one piece changed
    status = report[report.index("## PROOFREADING STATUS"):]
    assert "Files corrected: conclusion.tex" in status
    assert "SUCCEEDED (compiled by code after the agent's last edit)" in status
    assert "Paper: paper_workspace/final_paper.pdf" in status and "give your final answer now" in status
    saved = (tmp_path / "proofreading_agent" / "proofreading_report.md").read_text(encoding="utf-8")
    assert "conclusion.tex line 1: added a missing word." in saved and "## PROOFREADING STATUS" in saved
    assert rs.run_state(str(tmp_path))["proofreading"] == rs.PROOFREADING_FILE


def test_corrections_that_do_not_compile_are_undone(tmp_path, monkeypatch):
    paper = _compiled_paper(tmp_path)
    before = (paper / "conclusion.tex").read_text(encoding="utf-8")
    agent, model, compiled = _proofreader(
        tmp_path, monkeypatch, EDIT, 'final_answer("conclusion.tex line 1: added a missing word.")', compiles=False)
    report = agent("Proofread the paper.")
    assert len(compiled) == 1
    assert (paper / "conclusion.tex").read_text(encoding="utf-8") == before
    assert pw.pdf_question_marks(str(paper / "final_paper.pdf")) == []        # a real PDF again, not the half-made one
    status = report[report.index("## PROOFREADING STATUS"):]
    assert "did NOT compile. The version from before proofreading was put back by code" in status
    assert "Files corrected" not in status and "Paper: paper_workspace/final_paper.pdf" in status


def test_corrections_that_delete_text_are_undone(tmp_path, monkeypatch):
    """An edit that replaces the rest of a section by one sentence removes the section, and the paper still compiles."""
    paper = _compiled_paper(tmp_path)
    before = (paper / "results.tex").read_text(encoding="utf-8")
    assert len(before.split()) > 300
    wipe = ('text = see_file(filename="paper_workspace/results.tex")\n'
            'print(replace_text(filename="paper_workspace/results.tex", old_text=text[text.index("Accuracy was"):], '
            'new_text="Accuracy was 0.6841."))')
    agent, model, compiled = _proofreader(
        tmp_path, monkeypatch, wipe, 'final_answer("results.tex: corrected the wording of the first sentence.")')
    report = agent("Proofread the paper.")
    assert (paper / "results.tex").read_text(encoding="utf-8") == before
    assert (paper / pw.LAST_COMPILED_DIR / "results.tex").read_text(encoding="utf-8") == before
    assert compiled == []                                   # put back from the copy; nothing had to be compiled
    status = report[report.index("## PROOFREADING STATUS"):]
    import re
    assert re.search(r"The edits removed text from the paper \(results\.tex: \d{3} -> \d words\)", status), status
    assert "was put back by code" in status and "Files corrected" not in status
    assert "Paper: paper_workspace/final_paper.pdf" in status
    assert pw.pdf_question_marks(str(paper / "final_paper.pdf")) == []


def test_nothing_to_correct_is_a_result(tmp_path, monkeypatch):
    _compiled_paper(tmp_path)
    agent, model, compiled = _proofreader(tmp_path, monkeypatch, 'final_answer("No corrections were needed.")')
    report = agent("Proofread the paper.")
    assert compiled == [] and "No file was changed by the agent. The paper is as it was before proofreading." in report
    assert "Defects code still finds in the paper: none" in report
    assert os.path.isfile(tmp_path / rs.PROOFREADING_FILE)
    # proofread before it was reviewed: the block names the stage that is left instead of ending the project
    assert "this paper has no review" in report and "call it now" in report and "give your final answer now" not in report


def test_marks_are_repaired_by_code_before_the_agent_starts(tmp_path, monkeypatch):
    """A paper written before this fix (the sixteenth run's own): '??' in the PDF, removed without a model."""
    _compiled_paper(tmp_path, "Label smoothing and calibration. See Figure ?? for the means.")
    fix = "results.tex: \\ref{fig:mean_ece_vs_epsilon}: no such label (it would print as '??'); replaced by words"
    agent, model, compiled = _proofreader(
        tmp_path, monkeypatch, 'final_answer("No corrections were needed.")', fixes=[fix])
    report = agent("Proofread the paper.")
    assert len(compiled) == 1
    task = model.prompts[0]
    assert "## ALREADY REPAIRED BY CODE" in task and "fig:mean_ece_vs_epsilon" in task
    assert "none: no reference or citation is printed" in task
    assert "Repaired by code before proofreading: results.tex" in report
    assert "No file was changed by the agent." in report and "Defects code still finds in the paper: none" in report


# ---- 8. the state of a run, and the manager's last decision --------------------------------------------------------

def test_the_next_stage_is_read_from_the_files(tmp_path):
    workspace = str(tmp_path)
    assert rs.run_state(workspace)["next"] == "ideation_agent" and not rs.has_progress(workspace)
    assert rs.unfinished_stage(workspace, set()) is None

    (tmp_path / "working_idea.json").write_text('{"Name": "label_smoothing"}', encoding="utf-8")
    assert rs.run_state(workspace)["next"] == "experimentation_agent" and rs.has_progress(workspace)
    assert rs.unfinished_stage(workspace, set()) is None          # starting an experiment is the manager's decision

    make_experiment(tmp_path)
    assert rs.run_state(workspace)["next"] == "resource_preparation_agent"
    assert rs.unfinished_stage(workspace, set())["agent"] == "resource_preparation_agent"
    assert rs.unfinished_stage(workspace, {"resource_preparation_agent"})["agent"] == "writeup_agent"
    assert rs.unfinished_stage(workspace, {"resource_preparation_agent", "writeup_agent"}) is None   # tried; it may fail

    assert pw.prepare_paper_workspace(workspace)["ready"]
    paper = tmp_path / "paper_workspace"
    (paper / "references.bib").write_text(BIB, encoding="utf-8")
    assert rs.run_state(workspace)["next"] == "writeup_agent"
    assert rs.unfinished_stage(workspace, set())["agent"] == "writeup_agent"

    (paper / "final_paper.tex").write_text("\\documentclass{article}", encoding="utf-8")
    assert rs.run_state(workspace)["next"] == "writeup_agent"      # a .tex that never compiled is not a paper
    (paper / "final_paper.pdf").write_bytes(b"%PDF-1.5")
    assert rs.run_state(workspace)["next"] == "reviewer_agent"
    stage = rs.unfinished_stage(workspace, {"writeup_agent"})
    assert stage["agent"] == "reviewer_agent" and "has not been reviewed" in stage["reason"]
    assert rs.unfinished_stage(workspace, {"reviewer_agent"})["agent"] == "proofreading_agent"
    assert rs.unfinished_stage(workspace, {"reviewer_agent", "proofreading_agent"}) is None

    os.makedirs(tmp_path / "reviewer_agent")
    (tmp_path / rs.REVIEW_FILE).write_text(REVIEW, encoding="utf-8")
    state = rs.run_state(workspace)
    assert state["next"] == "proofreading_agent" and state["review_score"] == 4
    assert rs.unfinished_stage(workspace, set())["agent"] == "proofreading_agent"

    os.makedirs(tmp_path / "proofreading_agent")
    (tmp_path / rs.PROOFREADING_FILE).write_text("No corrections were needed.", encoding="utf-8")
    assert rs.run_state(workspace)["next"] is None and rs.unfinished_stage(workspace, set()) is None
    block = rs.workspace_state_block(workspace)
    assert "- Review: reviewer_agent/review_report.md (overall score 4 of 10)" in block and "NEXT STAGE: none." in block


def _manager(tmp_path, monkeypatch, blocks, reviewer_blocks=(), proofreader_blocks=()):
    from freephdlabor.agents.manager_agent import ManagerAgent
    reviewer, _ = _reviewer(tmp_path, monkeypatch, *reviewer_blocks)
    proofreader, _, _ = _proofreader(tmp_path, monkeypatch, *proofreader_blocks)
    model = _Model(*blocks)
    manager = ManagerAgent(model=model, interpreter=None, workspace_dir=str(tmp_path),
                           managed_agents=[reviewer, proofreader], enable_auto_compaction=False)
    return manager, model


def test_a_project_is_not_ended_with_the_review_stages_left(tmp_path, monkeypatch):
    """The end of the sixteenth run, with the manager's own decision: a paper exists and it stops."""
    _compiled_paper(tmp_path)
    stop = 'final_answer("The paper is written: paper_workspace/final_paper.pdf. It did not pass every check.")'
    manager, model = _manager(
        tmp_path, monkeypatch,
        [stop,
         'report = reviewer_agent(task="Review the paper paper_workspace/final_paper.pdf.")\nprint(report)',
         stop,
         'report = proofreading_agent(task="Proofread the paper and compile it.")\nprint(report)',
         'final_answer("Paper written, reviewed (overall 4 of 10) and proofread.")'],
        reviewer_blocks=['final_answer("""' + REVIEW + '""")'],
        proofreader_blocks=['final_answer("No corrections were needed.")'],
    )
    result = str(manager.run("Run the research project."))

    assert "reviewed (overall 4 of 10) and proofread" in result and len(model.prompts) == 5
    assert "The project is not finished: paper_workspace/final_paper.pdf exists and has not been reviewed" in model.prompts[1]
    assert "report = reviewer_agent(task=" in model.prompts[1] and "Refusal 1 of 2" in model.prompts[1]
    assert "REVIEW STATUS" in model.prompts[2] and "Overall score: 4 of 10" in model.prompts[2]
    assert "has not been proofread" in model.prompts[3] and "report = proofreading_agent(task=" in model.prompts[3]
    assert "PROOFREADING STATUS" in model.prompts[4]
    assert os.path.isfile(tmp_path / rs.REVIEW_FILE) and os.path.isfile(tmp_path / rs.PROOFREADING_FILE)
    assert rs.run_state(str(tmp_path))["next"] is None


def test_the_check_on_the_final_answer_is_bounded(tmp_path, monkeypatch):
    _compiled_paper(tmp_path)
    stop = 'final_answer("The user asked for the paper only; it is at paper_workspace/final_paper.pdf.")'
    manager, model = _manager(tmp_path, monkeypatch, [stop, stop, stop])
    assert "paper only" in str(manager.run("Write the paper only."))
    assert len(model.prompts) == 3 and "Refusal 2 of 2" in model.prompts[2]
    assert manager.finish_pipeline_by_code() == []          # ended on purpose: code does not run the stage either
    assert not os.path.exists(tmp_path / rs.REVIEW_FILE)


def test_a_project_without_results_may_end(tmp_path, monkeypatch):
    (tmp_path / "working_idea.json").write_text('{"Name": "label_smoothing"}', encoding="utf-8")
    manager, model = _manager(tmp_path, monkeypatch, ['final_answer("The experiment could not be run: no GPU is free.")'])
    assert "no GPU is free" in str(manager.run("Run the research project."))
    assert len(model.prompts) == 1


def test_delegations_are_counted_even_when_refused_by_code(tmp_path, monkeypatch):
    reviewer, model = _reviewer(tmp_path, monkeypatch)
    assert reviewer.delegations == 0
    assert "NOT STARTED" in reviewer("Review the paper.") and reviewer.delegations == 1 and model.prompts == []
    assert reviewer.runs == 0 and not reviewer.had_its_chance        # called, but it never started


def test_a_stage_called_before_its_input_existed_is_still_open(tmp_path, monkeypatch):
    """The manager calls the reviewer while no paper exists ("NOT STARTED"), the paper is written, and the
    manager ends: the review is still owed. Counting that first call as the stage's turn lost it."""
    manager, _ = _manager(tmp_path, monkeypatch, [],
                          reviewer_blocks=['final_answer("""' + REVIEW + '""")'],
                          proofreader_blocks=['final_answer("No corrections were needed.")'])
    reviewer = manager.managed_agents["reviewer_agent"]
    assert "NOT STARTED" in reviewer("Review the paper.") and reviewer.delegations == 1
    _compiled_paper(tmp_path)
    stage = manager.open_stage()
    assert stage["agent"] == "reviewer_agent" and "reviewer_agent has not run in this run" in stage["reason"]
    assert [name for name, _ in manager.finish_pipeline_by_code()] == ["reviewer_agent", "proofreading_agent"]
    assert reviewer.delegations == 2 and reviewer.runs == 1 and os.path.isfile(tmp_path / rs.REVIEW_FILE)


def test_code_calls_a_stage_that_refuses_to_start_only_once(tmp_path, monkeypatch):
    _compiled_paper(tmp_path)
    manager, _ = _manager(tmp_path, monkeypatch, [], proofreader_blocks=['final_answer("No corrections were needed.")'])
    reviewer = manager.managed_agents["reviewer_agent"]
    monkeypatch.setattr(reviewer, "before_delegation", lambda task, kwargs: (task, "NOT STARTED: the PDF cannot be read."))
    ran = manager.finish_pipeline_by_code()
    assert [name for name, _ in ran] == ["reviewer_agent", "proofreading_agent"] and "NOT STARTED" in ran[0][1]
    assert reviewer.delegations == 1 and reviewer.runs == 0


def test_a_hook_that_fails_does_not_cost_the_stage(tmp_path, monkeypatch):
    """The hooks read files written by models. An error in one is reported; the agent's work is kept."""
    _compiled_paper(tmp_path)
    agent, model = _reviewer(tmp_path, monkeypatch, 'final_answer("""' + REVIEW + '""")')

    def broken(*args, **kwargs):
        raise KeyError("pdf")

    monkeypatch.setattr(agent, "before_delegation", broken)
    monkeypatch.setattr(agent, "after_delegation", broken)
    report = agent("Review the paper.")
    assert len(model.prompts) == 1 and "Weaknesses: The abstract says ECE falls" in report
    assert "could not be written: KeyError: 'pdf'" in report


def test_manager_is_told_to_finish_whatever_the_score():
    from freephdlabor.prompts.manager_instructions import MANAGER_INSTRUCTIONS as text
    from freephdlabor.prompts.manager_instructions import MANAGER_OPERATING_RULES as rules
    assert "PAPER COMPILED,\n     WITH THE DEFECTS LISTED ABOVE" in rules and "Do NOT call writeup_agent again" in rules
    assert "13. FINISH THE PIPELINE, EACH STAGE ONCE." in rules and "RESULT, not a gate" in rules
    assert '14. A TASK THAT CONTAINS A "WORKSPACE STATE" BLOCK' in rules
    # the inherited instructions demanded another round for every score below 6
    for old in ("score < 6", "NEVER terminate", "Continue iterations", "Maximum 12 total agent calls",
                "past_ideas_and_results.md"):
        assert old not in text, old
    assert '"REVIEW STATUS"' in text and '"PROOFREADING STATUS"' in text and len(text) < 11_000


# ---- 9. continuing an earlier run ------------------------------------------------------------------------------------

def test_a_resumed_run_is_told_where_to_continue(tmp_path):
    _compiled_paper(tmp_path)
    task = rs.resume_task(str(tmp_path), "Finish the project.", "Does label smoothing help? Seeds 0 and 1.")
    assert task.startswith(rs.RESUME_MARKER)
    assert "- Experiment with results: experiment_runs/5bf9883e/experiments/" in task
    assert "- Paper, compiled PDF: paper_workspace/final_paper.pdf" in task and "- Review: not written" in task
    assert "- NEXT STAGE: reviewer_agent." in task and "do not run them again" in task
    assert "## INSTRUCTION FOR THIS RUN (from the user)\nFinish the project." in task
    assert "## ORIGINAL REQUEST OF THE PROJECT (recorded when it started)\nDoes label smoothing help? Seeds 0 and 1." in task
    plain = rs.resume_task(str(tmp_path), None, None)
    assert rs.DEFAULT_RESUME_INSTRUCTION in plain and "ORIGINAL REQUEST" not in plain


def test_launcher_builds_the_resume_task_from_the_workspace():
    source = open(os.path.join(ROOT, "launch_multiagent.py"), encoding="utf-8").read()
    assert "task = resume_task(results_base_dir, args.task, earlier[0] if earlier else None)" in source
    assert "Meticulously analyze the existing files" not in source
    assert source.index("earlier = load_user_tasks(results_base_dir)") < source.index("record_user_task(results_base_dir")


# ---- 10. the idea keeps the user's settings -------------------------------------------------------------------------

class _Writer:
    def __init__(self):
        self.prompts = []

    def generate(self, messages, **kwargs):
        first = messages[0]
        content = first["content"] if isinstance(first, dict) else first.content
        if isinstance(content, list):
            content = "".join(part.get("text", "") for part in content)
        self.prompts.append(str(content))
        return types.SimpleNamespace(content='```json\n{"Name": "label_smoothing"}\n```')


REQUEST = ("Does label smoothing improve calibration? Model: one ResNet-18-style CNN, under 15M parameters. "
           "Loss: cross-entropy with label smoothing epsilon in {0.0, 0.05, 0.1, 0.2}. Training: 10 epochs per run.")


def test_idea_tools_read_the_users_request_themselves(tmp_path):
    """The run: the agent passed the topic only; the idea had a three-layer CNN and 100 epochs."""
    from freephdlabor.toolkits.generate_idea_tool import GenerateIdeaTool
    from freephdlabor.toolkits.refine_idea_tool import RefineIdeaTool
    record_user_task(str(tmp_path), REQUEST)
    generate = GenerateIdeaTool(model=None, working_dir=str(tmp_path))
    generate.model = _Writer()
    assert json.loads(generate.forward("label smoothing and calibration of CNNs")) == {"Name": "label_smoothing"}
    prompt = generate.model.prompts[0]
    assert "THE USER'S OWN REQUEST (word for word):" in prompt and REQUEST in prompt
    assert "is FIXED" in prompt and "no early stopping or extra epochs that the request does not name" in prompt

    refine = RefineIdeaTool(model=None, working_dir=str(tmp_path))
    refine.model = _Writer()
    refine.forward('{"Name": "label_smoothing"}', "Make the rationale sharper.")
    assert REQUEST in refine.model.prompts[0] and "Make the rationale sharper." in refine.model.prompts[0]

    # the request is not repeated when the agent passed it on in full, and nothing is added where none is recorded
    generate.model = _Writer()
    generate.forward("Task: " + REQUEST)
    assert generate.model.prompts[0].count(REQUEST) == 1 and "THE USER'S OWN REQUEST" not in generate.model.prompts[0]
    bare = GenerateIdeaTool(model=None)
    bare.model = _Writer()
    bare.forward("topic only")
    assert "THE USER'S OWN REQUEST" not in bare.model.prompts[0]


def test_ideation_agent_builds_its_tools_with_the_workspace(tmp_path, monkeypatch):
    from freephdlabor.agents.ideation_agent import IdeationAgent
    monkeypatch.chdir(tmp_path)
    agent = IdeationAgent(model=_Model(), workspace_dir=str(tmp_path), name="ideation_agent", description="d",
                          enable_auto_compaction=False)
    assert agent.tools["GenerateIdeaTool"].working_dir == str(tmp_path)
    assert agent.tools["RefineIdeaTool"].working_dir == str(tmp_path)


# ---- 11. found by running the stages with the real model, and by an independent review of the changes ---------------
#
# The stages after the write-up were run on the laptop with the real (small) model before the next node run. The
# reviewer opened the PDF with see_file (UnicodeDecodeError), then one of its model calls timed out: the error
# went to the manager as a failed line of code, no status block was written, the stage counted as called, and
# the project ended without a review. A second reader of the diff found the cases in the tests further down.

class _FailingModel(_Model):
    """Like _Model; a block that is an exception is raised instead of returned (a model call that fails)."""

    def generate(self, messages, **kwargs):
        if self.blocks and isinstance(self.blocks[0], BaseException):
            self.prompts.append("\n".join(str(m.content) for m in messages))
            raise self.blocks.pop(0)
        return super().generate(messages, **kwargs)

    __call__ = generate


def _script(model, *blocks):
    """Give a scripted model new blocks; exceptions among them are raised when their turn comes."""
    model.__class__ = _FailingModel
    model.blocks = list(blocks)
    return model


SERVER_ERROR = "the model server returned an answer that could not be read"


def test_a_stage_that_stops_with_an_error_is_reported_and_may_run_again(tmp_path, monkeypatch):
    _compiled_paper(tmp_path)
    agent, model = _reviewer(tmp_path, monkeypatch)
    _script(model, RuntimeError(SERVER_ERROR), 'final_answer("""' + REVIEW + '""")')

    report = agent("Review the paper.")
    assert report.startswith("Here is the final answer from your managed agent 'reviewer_agent':\n"
                             "NOT FINISHED: reviewer_agent stopped with an error before it gave an answer.")
    assert SERVER_ERROR in report and "Call reviewer_agent ONCE more with the same task" in report
    status = report[report.index("## REVIEW STATUS"):]
    assert "Review: NOT written. The agent stopped with an error before it answered." in status
    assert agent.delegations == 1 and agent.failures == 1 and not agent.had_its_chance
    assert not os.path.exists(tmp_path / rs.REVIEW_FILE)
    # the manager's closing check still asks for the stage, and says why
    stage = rs.unfinished_stage(str(tmp_path), set(), {"reviewer_agent": agent.last_error})
    assert stage["agent"] == "reviewer_agent"
    assert "reviewer_agent was called in this run and stopped with an error before it gave an answer" in stage["reason"]
    assert SERVER_ERROR in stage["reason"]

    report = agent("Review the paper.")
    assert "Review saved: reviewer_agent/review_report.md" in report and "NOT FINISHED" not in report
    assert agent.delegations == 2 and agent.failures == 1 and agent.had_its_chance and agent.last_error is None


def test_a_stage_that_fails_twice_has_had_its_chance(tmp_path, monkeypatch):
    _compiled_paper(tmp_path)
    agent, model = _reviewer(tmp_path, monkeypatch)
    _script(model, RuntimeError(SERVER_ERROR), RuntimeError(SERVER_ERROR))
    assert "ONCE more" in agent("Review the paper.") and not agent.had_its_chance
    report = agent("Review the paper.")
    assert "reviewer_agent has now run 2 times in this run, and its output does not exist. Do not call it again" in report
    assert "do not call reviewer_agent again. Go on to proofreading_agent" in report       # the status block agrees
    assert agent.had_its_chance and agent.failures == 2


def test_the_manager_is_sent_back_to_a_stage_that_stopped_with_an_error(tmp_path, monkeypatch):
    """What the real-model run did: reviewer failed, the manager ended the project, and that was accepted."""
    _compiled_paper(tmp_path)
    call = 'report = reviewer_agent(task="Review the paper paper_workspace/final_paper.pdf.")\nprint(report)'
    manager, model = _manager(
        tmp_path, monkeypatch,
        [call,
         'final_answer("The review could not be completed: the model server did not answer.")',
         call,
         'report = proofreading_agent(task="Proofread the paper and compile it.")\nprint(report)',
         'final_answer("Paper written, reviewed (overall 4 of 10) and proofread.")'],
        proofreader_blocks=['final_answer("No corrections were needed.")'],
    )
    _script(manager.managed_agents["reviewer_agent"].model.model,
            RuntimeError(SERVER_ERROR), 'final_answer("""' + REVIEW + '""")')
    result = str(manager.run("Run the research project."))

    assert "reviewed (overall 4 of 10) and proofread" in result and len(model.prompts) == 5
    assert "NOT FINISHED: reviewer_agent stopped with an error" in model.prompts[1]      # a report, not a traceback
    assert "Code execution failed" not in model.prompts[1]
    assert "The project is not finished" in model.prompts[2] and "stopped with an error before it gave an answer" in model.prompts[2]
    assert "Review saved: reviewer_agent/review_report.md" in model.prompts[3]
    assert os.path.isfile(tmp_path / rs.REVIEW_FILE) and os.path.isfile(tmp_path / rs.PROOFREADING_FILE)


def test_a_writeup_that_stops_with_an_error_after_the_pdf_goes_on_to_review(tmp_path, monkeypatch):
    _compiled_paper(tmp_path)
    agent, model = _writeup_agent(tmp_path, monkeypatch)
    _script(model, RuntimeError(SERVER_ERROR))
    report = agent("Write the paper.")
    assert "NOT FINISHED: writeup_agent stopped with an error" in report
    assert "An output of this stage is on disk" in report
    assert "Go on with the next stage; do not call writeup_agent again because of this error" in report
    assert "## PAPER STATUS" in report and "Verdict: PAPER READY" in report
    assert agent.failures == 1


def test_a_proofreader_that_stops_with_an_error_leaves_a_paper_and_is_called_again(tmp_path, monkeypatch):
    paper = _compiled_paper(tmp_path)
    before = (paper / "conclusion.tex").read_text(encoding="utf-8")
    agent, model, compiled = _proofreader(tmp_path, monkeypatch, compiles=False)
    _script(model, EDIT, RuntimeError(SERVER_ERROR))
    report = agent("Proofread the paper.")

    assert "NOT FINISHED: proofreading_agent stopped with an error" in report and "ONCE more with the same task" in report
    assert (paper / "conclusion.tex").read_text(encoding="utf-8") == before        # the edit did not compile: put back
    assert pw.pdf_question_marks(str(paper / "final_paper.pdf")) == []
    status = report[report.index("## PROOFREADING STATUS"):]
    assert "did NOT compile. The version from before proofreading was put back by code" in status
    assert "Next: call proofreading_agent ONCE more with the same task." in status
    assert not os.path.exists(tmp_path / rs.PROOFREADING_FILE)                     # the stage is still open
    stage = rs.unfinished_stage(str(tmp_path), {"reviewer_agent"}, {"proofreading_agent": agent.last_error})
    assert stage["agent"] == "proofreading_agent" and "stopped with an error" in stage["reason"]

    _script(model, RuntimeError(SERVER_ERROR))
    report = agent("Proofread the paper.")
    saved = (tmp_path / rs.PROOFREADING_FILE).read_text(encoding="utf-8")          # written now: the stage is closed
    assert "no answer: the agent stopped with an error" in saved and "## PROOFREADING STATUS" in saved
    assert "do not call proofreading_agent again because of this error" in report


def test_open_stages_are_run_by_code_when_the_manager_did_not_run_them(tmp_path, monkeypatch):
    """The manager's final answer is checked; a run that ends without one (all steps used, an error) is not."""
    _compiled_paper(tmp_path)
    manager, model = _manager(tmp_path, monkeypatch, [],
                              reviewer_blocks=['final_answer("""' + REVIEW + '""")'],
                              proofreader_blocks=['final_answer("No corrections were needed.")'])
    ran = manager.finish_pipeline_by_code()
    assert [name for name, _ in ran] == ["reviewer_agent", "proofreading_agent"]
    assert "Overall score: 4 of 10" in ran[0][1] and "## PROOFREADING STATUS" in ran[1][1]
    assert os.path.isfile(tmp_path / rs.REVIEW_FILE) and os.path.isfile(tmp_path / rs.PROOFREADING_FILE)
    assert manager.finish_pipeline_by_code() == [] and model.prompts == []         # nothing is open any more


def test_code_gives_a_failing_stage_two_calls_and_goes_on(tmp_path, monkeypatch):
    _compiled_paper(tmp_path)
    manager, _ = _manager(tmp_path, monkeypatch, [], proofreader_blocks=['final_answer("No corrections were needed.")'])
    _script(manager.managed_agents["reviewer_agent"].model.model, RuntimeError(SERVER_ERROR), RuntimeError(SERVER_ERROR))
    ran = manager.finish_pipeline_by_code()
    assert [name for name, _ in ran] == ["reviewer_agent", "reviewer_agent", "proofreading_agent"]
    assert not os.path.exists(tmp_path / rs.REVIEW_FILE) and os.path.isfile(tmp_path / rs.PROOFREADING_FILE)
    assert "this paper has no review" in ran[2][1]
    assert manager.finish_pipeline_by_code() == []


def test_code_runs_no_stage_without_results_or_against_the_manager(tmp_path, monkeypatch):
    (tmp_path / "working_idea.json").write_text('{"Name": "label_smoothing"}', encoding="utf-8")
    manager, _ = _manager(tmp_path, monkeypatch, [])
    assert manager.finish_pipeline_by_code() == []                 # no experiment: starting one is not code's decision
    _compiled_paper(tmp_path)
    manager._pipeline_refusals[("reviewer_agent", 0)] = manager.MAX_PIPELINE_REFUSALS + 1
    assert manager.finish_pipeline_by_code() == []                 # never called, and ended without it on purpose
    source = open(os.path.join(ROOT, "launch_multiagent.py"), encoding="utf-8").read()
    assert source.index("result = manager.run(task)") < source.index("manager.finish_pipeline_by_code()")


class _Server:
    """A model whose first calls fail with the given errors."""

    def __init__(self, *errors):
        self.errors, self.calls = list(errors), 0

    def generate(self, messages, **kwargs):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return types.SimpleNamespace(content="ok", token_usage=None)


@pytest.mark.parametrize("errors, calls, outcome", [
    (["connection", "connection"], 3, "ok"),            # the server answers at the third attempt
    (["connection", "connection", "connection"], 3, "APIConnectionError"),
    (["timeout"], 2, "ok"),
    (["timeout", "timeout"], 2, "Timeout"),             # a timeout gets one more attempt: each can take half an hour
    (["context"], 1, "ContextWindowExceededError"),     # the same prompt is too long the second time as well
    (["value"], 1, "ValueError"),
])
def test_a_model_call_that_meets_a_server_error_is_repeated(tmp_path, monkeypatch, errors, calls, outcome):
    import litellm
    from freephdlabor.logging.llm_logger import LoggingLiteLLMModel
    make = {
        "connection": lambda: litellm.APIConnectionError("Ollama_chatException - Connection refused", "ollama", "m"),
        "timeout": lambda: litellm.Timeout("Connection timed out after 1800.0 seconds.", "m", "ollama"),
        "context": lambda: litellm.ContextWindowExceededError("prompt is too long", "m", "ollama"),
        "value": lambda: ValueError("not JSON"),
    }
    monkeypatch.setattr(LoggingLiteLLMModel, "TRANSIENT_RETRY_DELAYS", (0, 0))
    server = _Server(*(make[name]() for name in errors))
    model = LoggingLiteLLMModel(server, {"agent_name": "reviewer_agent"}, str(tmp_path / "log" / "calls.jsonl"))
    try:
        result = model.generate([{"role": "user", "content": "hi"}]).content
    except Exception as e:  # noqa: BLE001
        result = type(e).__name__
    assert (server.calls, result) == (calls, outcome)
    logged = [json.loads(line)["status"] for line in open(tmp_path / "log" / "calls.jsonl", encoding="utf-8")]
    assert logged.count("transient_retry") == calls - 1 and logged[-1] == ("success" if outcome == "ok" else "error")


def test_see_file_shows_the_text_of_a_pdf_and_names_other_binary_files(tmp_path):
    """The reviewer opened final_paper.pdf with see_file: UnicodeDecodeError, and a step of 13 minutes lost."""
    from freephdlabor.toolkits.general_tools.file_editing.file_editing_tools import SeeFile
    _pdf(tmp_path / "final_paper.pdf", "Label smoothing and calibration. See Figure ?? for the means.")
    (tmp_path / "plot.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\xff\xd8")
    (tmp_path / "weights.dat").write_bytes(b"\x00\x01\x02\xff")
    (tmp_path / "broken.pdf").write_bytes(b"not a pdf at all")
    (tmp_path / "latin.txt").write_bytes("caf\xe9 au lait".encode("cp1252"))
    (tmp_path / "notes.txt").write_bytes(b"line one\r\nline two\r\n")
    see = SeeFile(working_dir=str(tmp_path)).forward
    shown = see("final_paper.pdf")
    assert shown.startswith("[final_paper.pdf is a PDF.") and "See Figure ?? for the means." in shown and "[page 1]" in shown
    assert "is not a text file" in see("plot.png") and "is not a text file" in see("weights.dat")
    assert "its text could not be read" in see("broken.pdf")
    assert see("latin.txt").startswith("caf") and see("latin.txt").endswith(" au lait")   # shown, not an exception
    assert see("notes.txt") == "line one\nline two\n"
    assert "is a directory" in see(".") and "does not exist" in see("nope.txt")


def test_latex_keeps_its_backslashes_when_written_through_a_python_string():
    from freephdlabor.toolkits.general_tools.file_editing.file_editing_tools import restore_latex_backslashes as restore
    mangled = "see Figure~\ref{fig:x}, \begin{table} \frac{1}{2} \alpha \vspace{1em} \textbf{a} \noindent b"
    assert "\r" in mangled and "\t" in mangled                       # what Python makes of it without the r prefix
    assert restore(mangled) == (r"see Figure~\ref{fig:x}, \begin{table} \frac{1}{2} \alpha \vspace{1em} "
                                r"\textbf{a} \noindent b")
    untouched = "a\r\nb\tindented\nnext line\n\ttab at start\nu is a letter"
    assert restore(untouched) == untouched                           # line ends, tabs and line breaks stay


def test_replace_text_changes_one_piece_and_nothing_else(tmp_path):
    """modify_file takes line numbers, which see_file does not show: a miscounted range overwrote the next paragraph."""
    from freephdlabor.toolkits.general_tools.file_editing.file_editing_tools import ReplaceText
    path = tmp_path / "results.tex"
    original = ("\\section{Results}\r\nAs shown in Figure~\\ref{fig:acc}, teh accuracy\r\nrises. The accuracy rises.\r\n"
                "See Table~\\ref{tab:x}.\r\n")
    path.write_bytes(original.encode("utf-8"))
    replace = ReplaceText(working_dir=str(tmp_path)).forward

    def text():
        return path.read_bytes().decode("utf-8")

    assert replace("results.tex", "teh accuracy", "the accuracy").startswith("Replaced 1 occurrence in results.tex at line 2")
    assert text() == original.replace("teh", "the")                  # one word; the line ends are as they were
    # "\ref" written without the r prefix arrives as a carriage return and "ef": found all the same
    assert "Replaced 1" in replace("results.tex", "As shown in Figure~\ref{fig:acc},", "As the results show,")
    assert "As the results show, the accuracy\r\nrises." in text()
    assert "Replaced 1" in replace("results.tex", "See Table~\\ref{tab:x}.", "See \textbf{Table}~\ref{tab:x}.")
    assert text().endswith("See \\textbf{Table}~\\ref{tab:x}.\r\n")  # and written back as LaTeX
    assert "Replaced 1" in replace("results.tex", "the accuracy rises.", "the accuracy rises.")   # across a line end
    before = text()
    assert "was not found" in replace("results.tex", "no such words", "x") and text() == before
    path.write_text("the same words. the same words.\n", encoding="utf-8")
    assert "occurs 2 times" in replace("results.tex", "the same words", "x")
    assert "old_text is empty" in replace("results.tex", "  ", "x")
    assert "does not exist" in replace("nope.tex", "a", "b") and "Access denied" in replace("../outside.tex", "a", "b")
    os.makedirs(tmp_path / ".last_compiled")
    (tmp_path / ".last_compiled" / "results.tex").write_text("kept words\n", encoding="utf-8")
    assert "is a copy kept by code" in replace(".last_compiled/results.tex", "kept", "lost")


def test_the_proofreader_edits_with_replace_text(tmp_path, monkeypatch):
    from freephdlabor.prompts.proofreading_instructions import PROOFREADING_INSTRUCTIONS as text
    agent, _, _ = _proofreader(tmp_path, monkeypatch)
    assert "replace_text" in agent.tools and "modify_file" not in agent.tools
    assert "replace_text(filename, old_text, new_text)" in text and "modify_file" not in text
    assert 'r"..."' in text and "line numbers" not in text


@pytest.mark.parametrize("text", [
    "ECE decreases as the smoothing value goes from 0.0 to 0.2.",
    "Accuracy drops when epsilon is varied from 0.0 to 0.2.",
    "Test accuracy rose from 0.56 to 0.57 and 0.01 of that is noise.",
    "Accuracy decreased with epsilon from 0.0 to 0.2.",
    "ECE decreased as epsilon increased from 0.0 to 0.2.",
    "The loss fell for learning rates from 0.01 to 0.1.",
    "Accuracy decreased from 0.56 to 55\\%.",
    "We reduced the batch size. Epsilon ranges from 0.0 to 0.2.",
])
def test_a_true_sentence_about_a_sweep_is_not_a_contradiction(text):
    """Each of these was reported as a claim that its own numbers contradict: the section was written again and
    the reviewer was handed a defect that is none."""
    assert pw.direction_contradictions(text) == []


@pytest.mark.parametrize("text, reason", [
    ("Label smoothing reduces the mean ECE from 0.0426 to 0.0697.", "0.0697 is larger than 0.0426"),
    ("We see a decrease in ECE from 0.04 to 0.06.", "0.06 is larger than 0.04"),
    ("The error dropped, on average, from 0.10 to 0.12.", "0.12 is larger than 0.10"),
    ("Accuracy increased slightly from 0.56 to 0.55.", "0.55 is smaller than 0.56"),
])
def test_a_claim_about_the_numbers_themselves_is_still_read(text, reason):
    found = pw.direction_contradictions(text)
    assert len(found) == 1 and found[0].endswith(reason)


@pytest.mark.parametrize("text, score", [
    ("Overall: 4.", 4), ("Overall: 10.", 10), ("Overall rating: 6.", 6), ("Overall score (1 to 10): 7.\nConfidence: 4.", 7),
    ("## Overall\n\n4/10\n", 4), ("## Overall\n\n**4**\n", 4), ("### Overall:\n6\n", 6), ("## Overall\n\n4 out of 10.\n", 4),
    ("## Overall\n\n4 runs are too few to say.", None), ("Overall: 4.5", None), ("Overall: 45", None),
])
def test_a_score_is_read_with_a_full_stop_and_not_from_a_sentence(text, score):
    """'Overall: 4.' was not read: the review was refused twice and saved as 'score not stated'."""
    assert rs.review_scores(text).get("overall") == score


def test_a_pdf_in_another_folder_is_not_the_compiled_paper(tmp_path, monkeypatch):
    paper = _compiled_paper(tmp_path)
    assert pw.find_paper(str(tmp_path)) == {"tex": "paper_workspace/final_paper.tex", "pdf": "paper_workspace/final_paper.pdf"}
    (tmp_path / "final_paper.pdf").write_bytes((paper / "final_paper.pdf").read_bytes())     # a copy an agent made
    os.remove(paper / "final_paper.pdf")
    assert pw.find_paper(str(tmp_path)) == {"tex": "paper_workspace/final_paper.tex"}        # this source has no PDF
    os.remove(paper / "final_paper.tex")
    assert pw.find_paper(str(tmp_path)) == {"pdf": "final_paper.pdf"}                        # a PDF alone can be read


def test_a_copy_of_the_pdf_does_not_stop_a_broken_paper_from_being_put_back(tmp_path, monkeypatch):
    paper = _compiled_paper(tmp_path)
    (tmp_path / "final_paper.pdf").write_bytes((paper / "final_paper.pdf").read_bytes())
    before = (paper / "conclusion.tex").read_text(encoding="utf-8")
    agent, model, compiled = _proofreader(
        tmp_path, monkeypatch, EDIT, 'final_answer("conclusion.tex: corrected one sentence.")', compiles=False)
    report = agent("Proofread the paper.")
    assert (paper / "conclusion.tex").read_text(encoding="utf-8") == before
    assert "did NOT compile. The version from before proofreading was put back by code" in report
    assert "SUCCEEDED" not in report and os.path.isfile(paper / "final_paper.pdf")


def test_only_the_paper_itself_is_kept_as_the_version_that_compiled(tmp_path):
    folder = tmp_path / "paper_workspace"
    folder.mkdir()
    for name in ("final_paper.tex", "final_paper.pdf", "test.tex", "test.pdf"):
        (folder / name).write_text(name, encoding="utf-8")
    assert pw.keep_compiled_version(str(folder / "final_paper.tex"))
    assert pw.keep_compiled_version(str(folder / "test.tex")) is None      # a test of one section: not the paper
    assert os.path.isfile(folder / pw.LAST_COMPILED_DIR / "final_paper.pdf")
    os.remove(folder / "final_paper.pdf")
    assert "final_paper.pdf" in pw.restore_compiled_version(str(tmp_path))


def test_labels_in_files_that_sections_include_are_known(tmp_path, monkeypatch):
    source = "\\section{Results}\\label{sec:results}\n\\input{results_table}\nSee Table~\\ref{tab:main}.\n"
    paper = _latex_paper(tmp_path, results=source)
    (paper / "results_table.tex").write_text(
        "\\begin{table}\\caption{Runs.}\\label{tab:main}\\end{table}\n% \\input{left_out}\n", encoding="utf-8")
    tool, seen = _compiler(tmp_path, monkeypatch)
    result = json.loads(tool.forward("paper_workspace/final_paper.tex"))
    assert result["success"] and result["fixes_applied"] == []
    assert (paper / "results.tex").read_text(encoding="utf-8") == source
    files = [os.path.basename(path) for path in tool._find_all_latex_files(str(paper / "final_paper.tex"))]
    assert files == ["final_paper.tex", "results.tex", "results_table.tex"]


def test_citations_stay_when_the_bibliography_produced_nothing(tmp_path, monkeypatch):
    """BibTeX stopped (a broken entry, a missing style): pdflatex calls every key undefined. Removing 'the
    undefined keys' would have deleted every citation of the paper from its text."""
    warning = ("Package natbib Warning: Citation `guo2017calibration' on page 1 undefined on input line 2.\n"
               "Package natbib Warning: Citation `muller2019when' on page 1 undefined on input line 2.\n")
    paper = _latex_paper(tmp_path, results=TWO_CITATIONS)
    (paper / "references.bib").write_text(BIB2, encoding="utf-8")
    tool, seen = _compiler(tmp_path, monkeypatch, logs=[warning, warning])
    result = json.loads(tool.forward("paper_workspace/final_paper.tex"))
    assert result["success"] and len(seen) == 1
    assert (paper / "results.tex").read_text(encoding="utf-8") == TWO_CITATIONS
    assert result["no_citation_resolved"] is True and result["undefined_citations"] == ["guo2017calibration", "muller2019when"]
    assert "NO citation of the paper was resolved" in result["note"] and "Do not remove the citations" in result["note"]


@pytest.mark.parametrize("text, defined, expected", [
    ("Table~\\ref{results} lists the runs.", {"sec:results"}, "The table lists the runs."),      # not the section
    ("Section~\\ref{results} lists them.", {"sec:results"}, "Section~\\ref{sec:results} lists them."),
    ("Figures \\ref{} and \\ref{Fig:x} show it.", {"fig:x"}, "Figure~\\ref{fig:x} show it."),      # was StopIteration
    ("As in \\ref{} here.", {"fig:x"}, "As in here."),
])
def test_references_are_repaired_in_the_cases_the_review_found(text, defined, expected):
    assert pw.repair_references(text, defined)[0] == expected


def test_citations_are_repaired_in_the_cases_the_review_found():
    known = {"known"}
    macro = "\\newcommand{\\mycite}[1]{\\cite{#1}}"
    assert pw.repair_citations(macro, known) == (macro, []) and pw.clean_citations(macro, known) == (macro, [])
    nested = "\\citetext{see \\citealp{known}} and \\citetext{see \\citealp{nope}}"
    assert pw.repair_citations(nested, known)[0] == "\\citetext{see \\citealp{known}} and \\citetext{see}"
    # a citation that is the subject of its sentence leaves words behind, not a sentence without a subject
    text = "\\citet{nope} show that it helps. As \\citet{nope} note, it varies. It helps \\citep{nope}."
    expected = "Earlier work show that it helps. As earlier work note, it varies. It helps."
    assert pw.repair_citations(text, known)[0] == expected and pw.clean_citations(text, known)[0] == expected
    assert pw.drop_citation_keys("A \\citep{a,b} and \\citet{b} say.", {"b"})[0] == "A \\citep{a} and earlier work say."


def test_a_commented_figure_does_not_cut_the_section():
    text = "Text one.\n% \\begin{figure} an old draft\nText two stays.\n"
    assert pw.strip_figures(text) == (text, 0)
    assert pw.strip_figures("Half 50\\% \\begin{figure}\n\\includegraphics{x.png}\nlost") == ("Half 50\\%\n", 1)


def test_the_kept_version_is_the_one_that_compiled_not_a_later_edit(tmp_path, monkeypatch):
    """The writeup agent can change a section after its last compilation. Copying the files as they are before
    proofreading paired those sources with the older PDF; a later 'put back' restored text that never compiled."""
    paper = _compiled_paper(tmp_path)
    assert pw.keep_compiled_version(str(paper / "final_paper.tex"))     # what the compiler tool does when it succeeds
    good = (paper / "conclusion.tex").read_text(encoding="utf-8")
    (paper / "conclusion.tex").write_text(good + "\n\\oops\n", encoding="utf-8")    # edited, never compiled
    agent, model, compiled = _proofreader(tmp_path, monkeypatch, 'final_answer("No corrections were needed.")',
                                          compiles=False)
    report = agent("Proofread the paper.")
    assert len(compiled) == 1                                           # code compiled what it found; it failed
    assert (paper / "conclusion.tex").read_text(encoding="utf-8") == good
    assert (paper / pw.LAST_COMPILED_DIR / "conclusion.tex").read_text(encoding="utf-8") == good
    assert "did not compile as they were found" in report and "The last version that compiled was put back" in report
    assert pw.pdf_question_marks(str(paper / "final_paper.pdf")) == []


def test_a_missing_review_is_the_next_stage_even_after_proofreading(tmp_path):
    """The run with the real model ended like this: a proofreading report, no review, and 'NEXT STAGE: none'."""
    _compiled_paper(tmp_path)
    os.makedirs(tmp_path / "proofreading_agent")
    (tmp_path / rs.PROOFREADING_FILE).write_text("No corrections were needed.", encoding="utf-8")
    state = rs.run_state(str(tmp_path))
    assert state["next"] == "reviewer_agent" and state["done"]["proofreading_agent"]
    block = rs.workspace_state_block(str(tmp_path))
    assert "- Review: not written" in block and "- NEXT STAGE: reviewer_agent." in block
    assert rs.unfinished_stage(str(tmp_path), set())["agent"] == "reviewer_agent"


# ---- 12. found by a second independent review of the changes --------------------------------------------------------
#
# A second reader ran the changed code against cases of its own and confirmed seven defects; each test below is one
# of them, or a case it could not confirm on a machine without pdflatex and that is closed all the same.

@pytest.mark.parametrize("call, hint", [
    (lambda agent: agent(task="Review the paper.", pdf_path="see_this_hint.pdf"), "see_this_hint.pdf"),
    (lambda agent: agent(task="Review the paper.", additional_args="see_this_hint.pdf"), "see_this_hint.pdf"),
    (lambda agent: agent("Review the paper.", {"pdf": "see_this_hint.pdf"}), "see_this_hint.pdf"),
    (lambda agent: agent(task="Review the paper.", max_steps=1, stream=True), "Review the paper."),
])
def test_a_call_written_another_way_still_starts_the_agent(tmp_path, monkeypatch, call, hint):
    """`reviewer_agent(task=..., pdf_path=...)` raised a TypeError before the agent's first step. Counted as a
    failed run, two such calls closed the stage: the project ended without a review, and the reviewer's model
    had not been called once."""
    _compiled_paper(tmp_path)
    agent, model = _reviewer(tmp_path, monkeypatch, 'final_answer("""' + REVIEW + '""")')
    report = call(agent)
    assert "Review saved: reviewer_agent/review_report.md" in report and "NOT FINISHED" not in report
    assert len(model.prompts) == 1 and hint in model.prompts[0]         # what the manager passed reached the agent
    assert (agent.runs, agent.failures, agent.had_its_chance) == (1, 0, True)


def test_an_error_in_the_program_is_not_called_a_model_error(tmp_path, monkeypatch):
    _compiled_paper(tmp_path)
    agent, _ = _reviewer(tmp_path, monkeypatch)

    def broken(*args, **kwargs):
        raise KeyError("state")

    monkeypatch.setattr(agent, "run", broken)
    report = agent("Review the paper.")
    assert "NOT FINISHED: reviewer_agent stopped with an error" in report and "KeyError" in report
    assert "it is an error in the program and not in your call" in report
    assert "a model call that failed" not in report


def test_refusals_given_before_a_failed_call_do_not_close_the_stage(tmp_path, monkeypatch):
    """Two final answers are refused, then the manager does call the reviewer, whose model call fails, and
    reports that. Counted per agent, this was 'the third final answer': it was accepted as if the reviewer had
    never been called, and code then left the review and the proofreading out 'on purpose'."""
    _compiled_paper(tmp_path)
    stops = ['final_answer("The paper is written (%d): paper_workspace/final_paper.pdf.")' % n for n in range(5)]
    call = 'report = reviewer_agent(task="Review the paper paper_workspace/final_paper.pdf.")\nprint(report)'
    manager, model = _manager(tmp_path, monkeypatch, [stops[0], stops[1], call, stops[2], stops[3], stops[4]],
                              proofreader_blocks=['final_answer("No corrections were needed.")'])
    reviewer = manager.managed_agents["reviewer_agent"]
    _script(reviewer.model.model, RuntimeError(SERVER_ERROR), 'final_answer("""' + REVIEW + '""")')
    manager.run("Run the research project.")

    assert len(model.prompts) == 6 and "Refusal 2 of 2" in model.prompts[2]
    assert "NOT FINISHED: reviewer_agent stopped with an error" in model.prompts[3]
    # after the failed call the count starts again, and the reason names the error
    assert "Refusal 1 of 2" in model.prompts[4] and "stopped with an error before it gave an answer" in model.prompts[4]
    assert (reviewer.runs, reviewer.failures, reviewer.had_its_chance) == (1, 1, False)
    # the manager gave up on a stage it had called: that stage was wanted, so code calls it once more
    ran = manager.finish_pipeline_by_code()
    assert [name for name, _ in ran] == ["reviewer_agent", "proofreading_agent"]
    assert os.path.isfile(tmp_path / rs.REVIEW_FILE) and os.path.isfile(tmp_path / rs.PROOFREADING_FILE)


def test_figures_in_comments_are_not_figures():
    commented = ("\\section{Results}\nAccuracy is 0.68.\n% \\begin{figure}[h]\n%   \\includegraphics{figures/acc.png}\n"
                 "%   \\caption{Accuracy.}\n% \\end{figure}\nThe ECE rises. This sentence must stay in the paper.\n")
    assert pw.strip_figures(commented) == (commented, 0)           # was: the sentence after it became a comment
    hint = ("\\section{Results}\n% no \\begin{figure} here, figures are added by a program\nParagraph one.\n\n"
            "Paragraph two.\n\\begin{figure}\n\\includegraphics{a.png}\n\\caption{A.}\n\\end{figure}\nLast paragraph.\n")
    assert pw.strip_figures(hint) == (
        "\\section{Results}\n% no \\begin{figure} here, figures are added by a program\nParagraph one.\n\n"
        "Paragraph two.\nLast paragraph.\n", 1)                    # was: everything from the comment on was cut
    alone = "A.\n% \\end{figure}\nB stays.\n"
    assert pw.strip_figures(alone) == (alone, 0)                   # was: "B stays." became a comment
    assert pw.strip_figures("A.\n% \\includegraphics{a.png}\nB.\n\\includegraphics{b.png}\nC.\n") == (
        "A.\n% \\includegraphics{a.png}\nB.\n\nC.\n", 1)
    # the command named in running text, with nothing of a figure after it: the text after it stays
    words = ("We do not use a \\begin{figure} environment here. More text.\n"
             "\\begin{table}\\caption{Runs.}\\end{table}\nEnd.\n")
    assert pw.strip_figures(words) == (words.replace("\\begin{figure}", ""), 0)
    # a figure the model began at the start of a line and did not end is still cut
    assert pw.strip_figures("Text one.\n\\begin{figure}[h]\n\\centering\n\\caption{The acc") == ("Text one.\n", 1)


def test_a_commented_figure_in_a_generated_section_costs_no_text(tmp_path):
    _workspace(tmp_path)
    text = ("\\section{Results}\nThe first paragraph.\n% \\begin{figure}[h]\n% \\includegraphics{figures/acc.png}\n"
            "% \\end{figure}\nThe second paragraph must stay in the paper. " + "word " * 300)
    _generator(tmp_path, text).forward("results", "Write it.")
    line = next(line for line in _section(tmp_path, "results").splitlines() if "The second paragraph must stay" in line)
    assert not line.lstrip().startswith("%")


SECTION_WITH_REFERENCES = (
    "\\section{Results}\\label{sec:results}\nWith the setup of Section~\\ref{sec:methods}, accuracy is in "
    "Table~\\ref{tab:main} \\cite{muller2019when}.\n\\begin{table}\\caption{Runs.}\\label{tab:main}\\end{table}\n")


def _paper_of_two_sections(tmp_path):
    paper = _latex_paper(tmp_path, results=SECTION_WITH_REFERENCES)
    main = (paper / "final_paper.tex").read_text(encoding="utf-8")
    (paper / "final_paper.tex").write_text(main.replace("\\input{results}", "\\input{methods}\n\\input{results}"),
                                           encoding="utf-8")
    (paper / "methods.tex").write_text("\\section{Methods}\\label{sec:methods}\nOne network.\n", encoding="utf-8")
    (paper / "one_section.tex").write_text(
        "\\documentclass{article}\n\\begin{document}\n\\input{results}\n\\end{document}\n", encoding="utf-8")
    return paper


def test_compiling_a_part_of_the_paper_repairs_nothing_in_it(tmp_path, monkeypatch):
    """An agent that hunts an error compiles results.tex, or a small file that includes it. The labels of the
    other sections are not in that file's tree: every correct reference to them was replaced by words in the
    real results.tex, before pdflatex ran and whatever it then said."""
    paper = _paper_of_two_sections(tmp_path)
    tool, seen = _compiler(tmp_path, monkeypatch)
    assert json.loads(tool.forward("paper_workspace/final_paper.tex"))["success"]
    assert (paper / "results.tex").read_text(encoding="utf-8") == SECTION_WITH_REFERENCES     # every label exists
    of_the_paper = tool.last_paper_result

    def pdflatex(path):
        if os.path.basename(path) == "results.tex":
            return {"success": False, "pdf_path": None, "errors": ["! LaTeX Error: Missing \\begin{document}."],
                    "log": ["Step 1"], "raw_latex_log": "! LaTeX Error: Missing \\begin{document}.\nl.1 \\section"}
        stem = os.path.splitext(path)[0]
        with open(stem + ".pdf", "wb") as fh:
            fh.write(b"%PDF-1.5")
        with open(stem + ".log", "w", encoding="utf-8") as fh:
            fh.write("LaTeX Warning: Reference `sec:methods' on page 1 undefined on input line 2.\n")
        return {"success": True, "pdf_path": stem + ".pdf", "errors": [], "log": ["Step 1"]}

    monkeypatch.setattr(tool, "_compile_latex_to_pdf", pdflatex)
    alone = json.loads(tool.forward("paper_workspace/results.tex"))
    assert alone["success"] is False and alone["fixes_applied"] == []
    assert "A section file cannot be compiled by itself" in alone["this_file_is_not_the_paper"]
    part = json.loads(tool.forward("paper_workspace/one_section.tex"))
    assert part["success"] and part["fixes_applied"] == [] and "undefined_references" not in part
    assert "Compile final_paper.tex to check the paper." in part["this_file_is_not_the_paper"] and "note" not in part
    assert (paper / "results.tex").read_text(encoding="utf-8") == SECTION_WITH_REFERENCES
    # what is known about the paper is still what its own compilation said
    assert tool.last_paper_result is of_the_paper and tool.last_result["file"] == "paper_workspace/one_section.tex"
    assert os.path.isfile(paper / pw.LAST_COMPILED_DIR / "final_paper.pdf") and tool.last_undefined == []


def test_a_section_compiled_last_does_not_unmake_the_paper(tmp_path, monkeypatch):
    """The status read 'the last run FAILED ... NO COMPILED PAPER' with final_paper.pdf on disk, and the
    manager's closing check asked for reviewer_agent in the same state."""
    paper = _compiled_paper(tmp_path)
    compile_paper = 'print(latex_compiler_tool(latex_file_path="paper_workspace/final_paper.tex"))'
    compile_part = 'print(latex_compiler_tool(latex_file_path="paper_workspace/results.tex"))'
    agent, model = _writeup_agent(tmp_path, monkeypatch, compile_paper, compile_part,
                                  'final_answer("The paper is compiled.")')

    def compile_file(path, *args):
        if path.endswith("final_paper.tex"):
            return json.dumps({"success": True, "pdf_path": str(paper / "final_paper.pdf"), "fixes_applied": []})
        return json.dumps({"success": False, "error": "LaTeX compilation failed after all attempts", "pdf_path": None,
                           "compilation_errors": ["! LaTeX Error: Missing \\begin{document}."]})

    monkeypatch.setattr(agent._compile_tool, "_compile", compile_file)
    report = agent("Write the paper.")
    status = report[report.index("## PAPER STATUS"):]
    assert "- Compilation: the last run SUCCEEDED" in status and "FAILED" not in status
    assert "After that the agent compiled paper_workspace/results.tex, which is not the paper" in status
    assert "NO COMPILED PAPER" not in status and "Verdict: PAPER READY" in status
    assert os.path.isfile(paper / "final_paper.pdf")

    # only a part was compiled: the status says so, and the paper is what is on disk
    agent, model = _writeup_agent(tmp_path, monkeypatch, compile_part, 'final_answer("The paper is compiled.")')
    monkeypatch.setattr(agent._compile_tool, "_compile", compile_file)
    status = agent("Write the paper.")
    assert "latex_compiler_tool was not run on the paper in this delegation (it compiled paper_workspace/results.tex" in status
    assert "NO COMPILED PAPER" not in status


def test_a_citation_in_a_comment_does_not_count_as_resolved(tmp_path, monkeypatch):
    """BibTeX produced nothing, so pdflatex names every printed key as undefined. One \\cite in a comment, with a
    key that is in references.bib, was counted as cited and not undefined: 'a citation resolved', and every
    real citation of the paper was removed from its text."""
    warning = ("Package natbib Warning: Citation `guo2017calibration' on page 1 undefined on input line 2.\n"
               "Package natbib Warning: Citation `muller2019when' on page 1 undefined on input line 2.\n")
    source = TWO_CITATIONS + "% Label smoothing was introduced by \\cite{szegedy2016rethinking}.\n"
    paper = _latex_paper(tmp_path, results=source)
    (paper / "references.bib").write_text(
        BIB2 + "@article{szegedy2016rethinking,\n title={Rethinking the Inception Architecture},\n author={Szegedy},\n"
               " year={2016}\n}\n", encoding="utf-8")
    tool, seen = _compiler(tmp_path, monkeypatch, logs=[warning, warning])
    result = json.loads(tool.forward("paper_workspace/final_paper.tex"))
    assert result["success"] and len(seen) == 1 and result["no_citation_resolved"] is True
    assert (paper / "results.tex").read_text(encoding="utf-8") == source
    assert not any("removed" in fix for fix in result["fixes_applied"])


def test_a_correction_that_compiled_stays_when_a_later_one_does_not(tmp_path, monkeypatch):
    """What code puts back is the last version that compiled. After one correction that compiled and one that
    did not, the status said 'the version from before proofreading was put back; the corrections are not in
    the paper', while the first correction was in the paper."""
    paper = _compiled_paper(tmp_path)
    results = (paper / "results.tex").read_text(encoding="utf-8")
    compile_it = 'print(latex_compiler_tool(latex_file_path="paper_workspace/final_paper.tex"))'
    second = ('print(replace_text(filename="paper_workspace/results.tex", old_text="Accuracy was 0.6841.", '
              'new_text="Accuracy was 0.6841 in every run."))')
    agent, model, compiled = _proofreader(tmp_path, monkeypatch, EDIT, compile_it, second, compile_it,
                                          'final_answer("I corrected two files; the last compilation failed.")')
    pdf = paper / "final_paper.pdf"

    def compile_paper(path, *args):
        compiled.append(path)
        if len(compiled) == 1:
            _pdf(pdf, "Label smoothing and calibration. A clean paper.", with_image=False)
            return json.dumps({"success": True, "pdf_path": str(pdf), "fixes_applied": []})
        pdf.write_text("half a paper", encoding="utf-8")
        return json.dumps({"success": False, "error": "LaTeX compilation failed after all attempts", "pdf_path": None,
                           "compilation_errors": ["! Undefined control sequence."]})

    monkeypatch.setattr(agent._compile_tool, "_compile", compile_paper)
    report = agent("Proofread the paper.")
    status = report[report.index("## PROOFREADING STATUS"):]
    assert len(compiled) == 2
    assert "Done, as the table shows." in (paper / "conclusion.tex").read_text(encoding="utf-8")   # compiled: it stays
    assert (paper / "results.tex").read_text(encoding="utf-8") == results                           # did not: undone
    assert "The last edit did NOT compile. The last version that compiled was put back by code" in status
    assert "It holds the corrections made before that edit, in: conclusion.tex." in status
    assert "the corrections are not in the paper" not in status
    assert pw.pdf_question_marks(str(pdf)) == []                                                    # a real PDF again


def test_a_second_review_call_that_fails_keeps_the_first_review(tmp_path, monkeypatch):
    """The report said 'the output of this stage exists' and, two lines on, 'Review: NOT written ... say that the
    paper could not be reviewed', with the review of the first call on disk."""
    _compiled_paper(tmp_path)
    agent, model = _reviewer(tmp_path, monkeypatch)
    _script(model, 'final_answer("""' + REVIEW + '""")', RuntimeError(SERVER_ERROR), RuntimeError(SERVER_ERROR))
    assert "Review saved" in agent("Review the paper.")
    report = agent("Review the paper again.")
    assert "An output of this stage is on disk" in report and "do not call reviewer_agent again because of this error" in report
    status = report[report.index("## REVIEW STATUS"):]
    assert "- Review: this call wrote none. The agent stopped with an error before it answered. The review saved " \
           "earlier is kept: reviewer_agent/review_report.md (overall score 4 of 10)." in status
    assert "NOT written" not in status and "could not be reviewed" not in status
    assert "- Next: call proofreading_agent ONCE, then give your final answer." in status
    assert "Overall: 4" in (tmp_path / rs.REVIEW_FILE).read_text(encoding="utf-8")
    # once the paper is proofread as well, nothing is left to call
    os.makedirs(tmp_path / "proofreading_agent")
    (tmp_path / rs.PROOFREADING_FILE).write_text("No corrections were needed.", encoding="utf-8")
    status = agent("Review the paper again.")
    assert "- Next: give your final answer now: the paper is reviewed and proofread." in status
    assert "call proofreading_agent" not in status[status.index("## REVIEW STATUS"):]


def test_latex_commands_in_a_saved_report_keep_their_backslashes(tmp_path, monkeypatch):
    """Seen with the real model: the reviewer quoted "\ref{fig:...}" in a string that was not a raw string, and
    the saved review had a carriage return and "ef{fig:...}" in its place."""
    paper = _compiled_paper(tmp_path)
    quoted = REVIEW.replace("Weaknesses: ", "Weaknesses: An undefined \\ref{fig:mean} and a \\textbf{bold} claim. ")
    agent, model = _reviewer(tmp_path, monkeypatch, 'final_answer("""' + quoted + '""")')
    assert "Review saved" in agent("Review the paper.")
    saved = (tmp_path / rs.REVIEW_FILE).read_bytes().replace(b"\r\n", b"\n")
    assert b"An undefined \\ref{fig:mean} and a \\textbf{bold} claim." in saved
    assert b"\r" not in saved and b"\t" not in saved
    proofreader, _, _ = _proofreader(
        tmp_path, monkeypatch, 'final_answer("results.tex: the \\ref{tab:x} had no label; \\textit{none} left.")')
    proofreader("Proofread the paper.")
    saved = (tmp_path / rs.PROOFREADING_FILE).read_bytes().replace(b"\r\n", b"\n")
    assert b"results.tex: the \\ref{tab:x} had no label; \\textit{none} left." in saved and b"\r" not in saved


def test_a_reviewer_that_fails_after_proofreading_does_not_send_the_paper_to_proofreading_again(tmp_path, monkeypatch):
    _compiled_paper(tmp_path)
    os.makedirs(tmp_path / "proofreading_agent")
    (tmp_path / rs.PROOFREADING_FILE).write_text("No corrections were needed.", encoding="utf-8")
    agent, model = _reviewer(tmp_path, monkeypatch)
    _script(model, RuntimeError(SERVER_ERROR), RuntimeError(SERVER_ERROR))
    first = agent("Review the paper.")
    assert "call reviewer_agent ONCE more" in first and "If that fails too, give your final answer" in first
    second = agent("Review the paper.")
    assert "- Next: do not call reviewer_agent again. Give your final answer and say in it that the paper could not " \
           "be reviewed." in second
    assert "proofreading_agent" not in second[second.index("## REVIEW STATUS"):]


BIB_WITH_SPECIALS = (
    "@misc{liu2025,\n  title = {Vision & Language with 50% of the labels},\n  author = {Liu, A. and Smith & Sons},\n"
    "  year = {2025},\n  note = {arXiv preprint arXiv:2501.00001},\n"
    "  url = {http://arxiv.org/abs/2501.00001v1?a=1&b=2%20c},\n}\n")


def test_the_bibliography_is_made_printable_before_the_paper_is_compiled(tmp_path, monkeypatch):
    """The entries are written from what arXiv and Semantic Scholar return, where a title is plain text. BibTeX
    copies '&' and '%' into final_paper.bbl, and pdflatex stops there in its second pass: an error on a line of
    a file no agent wrote, with the advice to fix 'the section file'."""
    paper = _latex_paper(tmp_path, results="\\section{Results}\\label{sec:results}\nKnown \\cite{liu2025}.\n")
    (paper / "references.bib").write_text(BIB_WITH_SPECIALS, encoding="utf-8")
    tool, seen = _compiler(tmp_path, monkeypatch)
    result = json.loads(tool.forward("paper_workspace/final_paper.tex"))
    bib = (paper / "references.bib").read_text(encoding="utf-8")
    assert result["success"]
    assert "  title = {Vision \\& Language with 50\\% of the labels},\n" in bib
    assert "  author = {Liu, A. and Smith \\& Sons},\n" in bib
    assert "  url = {http://arxiv.org/abs/2501.00001v1?a=1&b=2%20c},\n" in bib          # an address stays as it is
    assert bib.count("@misc{liu2025,") == 1 and bib.count("\n") == BIB_WITH_SPECIALS.count("\n")
    fixes = "\n".join(result["fixes_applied"])
    assert "references.bib: liu2025: special characters in the title were escaped" in fixes
    assert "\\cite{liu2025}" in (paper / "results.tex").read_text(encoding="utf-8")
    # escaped once, and left alone from then on
    assert json.loads(tool.forward("paper_workspace/final_paper.tex"))["fixes_applied"] == []
    assert (paper / "references.bib").read_text(encoding="utf-8") == bib


def test_bibliography_values_are_escaped_where_the_entry_is_written():
    from freephdlabor.toolkits.writeup.citation_search_tool import CitationSearchTool
    entry = CitationSearchTool()._generate_bibtex({
        "title": "Vision & Language: 50% fewer labels with x_i", "authors": ["Ann Liu", "Smith & Sons"],
        "year": 2025, "venue": "Journal of R&D", "url": "http://example.org/a_b?x=1&y=2"})
    assert "  title = {Vision \\& Language: 50\\% fewer labels with x\\_i}," in entry
    assert "  author = {Ann Liu and Smith \\& Sons}," in entry and "  journal = {Journal of R\\&D}," in entry
    assert "  url = {http://example.org/a_b?x=1&y=2}," in entry
    # what is LaTeX already stays, and a brace without a partner cannot end the entry early
    assert pw.bib_value("The $\\ell_1$ norm, already \\& escaped") == "The $\\ell_1$ norm, already \\& escaped"
    assert pw.bib_value("A $100 {laptop\n for  C#") == "A \\$100 laptop for C\\#"
    text, fixes = pw.sanitize_bibliography(BIB_WITH_SPECIALS)
    assert pw.sanitize_bibliography(text) == (text, []) and len(fixes) == 2


@pytest.mark.parametrize("value, expected", [
    # maths stays maths: "^" and "_" escaped inside it are errors of their own
    (r"Bounds in $O(n^2)$ and \(a_i^2\) for x_i", r"Bounds in $O(n^2)$ and \(a_i^2\) for x\_i"),
    # what code writes for a degree sign and a Greek letter (the compiler's own replacements) is left alone
    (r"360\ensuremath{^\circ} video with a \ensuremath{\beta}-VAE", r"360\ensuremath{^\circ} video with a \ensuremath{\beta}-VAE"),
    (r"Costs \$5 and 100% more, see \url{http://x.org/a_b?c=1&d=2}", r"Costs \$5 and 100\% more, see \url{http://x.org/a_b?c=1&d=2}"),
    (r"M{\"u}ller \& Sons at {NeurIPS}", r"M{\"u}ller \& Sons at {NeurIPS}"),
    (r"\texttt{snake_case} in C#", r"\texttt{snake\_case} in C\#"),
])
def test_escaping_a_bibliography_value_keeps_what_is_latex_already(value, expected):
    assert pw.bib_value(value) == expected and pw.bib_value(expected) == expected


def test_a_bibliography_field_that_is_not_one_piece_is_left_alone():
    """`#` joins strings in BibTeX. Escaped, the entry no longer parses, and a paper that compiled stops."""
    joined = ('@article{a2020,\n  title = {A} # " and " # {B & C},\n  journal = "Journal of " # "R&D",\n'
              '  note = {Deep {CNN}\n          & more},\n  doi = {10.1000/abc_def},\n  month = jan # "~15",\n}\n')
    assert pw.sanitize_bibliography(joined) == (joined, [])
    one_piece = '@article{a2020,\n  booktitle = "Proc. of R&D",\n  note = {100% of the data},\n}\n'
    text, fixes = pw.sanitize_bibliography(one_piece)
    assert '  booktitle = "Proc. of R\\&D",\n  note = {100\\% of the data},\n' in text and len(fixes) == 2


def test_a_character_pdflatex_cannot_print_is_replaced_and_the_paper_compiled_again(tmp_path, monkeypatch):
    """Metadata from publishers writes a hyphen as U+2010 and a minus as U+2212; pdflatex stops with "Unicode
    character (U+2010) not set up for use with LaTeX". In the bibliography that is an error in a file no agent
    wrote. pdflatex names the code point, so code replaces exactly that character and compiles again."""
    source = "\\section{Results}\\label{sec:results}\nSelf\u2010supervised models \\cite{liu2025} use the \u2113\u2081 norm.\n"
    paper = _latex_paper(tmp_path, results=source)
    (paper / "references.bib").write_text(
        "@misc{liu2025,\n  title = {Self\u2010Supervised Learning at \u22125 dB},\n  author = {Liu, A.},\n  year = {2025},\n}\n",
        encoding="utf-8")
    tool, _ = _compiler(tmp_path, monkeypatch)
    reports = [
        "! LaTeX Error: Unicode character \u2010 (U+2010)\n               not set up for use with LaTeX.\n\nl.2 Self\u2010",
        "! Package inputenc Error: Unicode char \u2113 (U+2113)\n(inputenc)                not set up for use with LaTeX."
        "\n\n! LaTeX Error: Unicode character ^^e2^^82^^81 (U+2081)\n               not set up for use with LaTeX.\n"
        "(./final_paper.bbl\n! LaTeX Error: Unicode character \u2212 (U+2212)\n               not set up for use with LaTeX.",
    ]
    seen = []

    def pdflatex(path):
        seen.append((paper / "results.tex").read_text(encoding="utf-8"))
        if reports:
            raw = reports.pop(0)
            return {"success": False, "pdf_path": None, "errors": [raw.split("\n")[0]], "log": ["Step 1"],
                    "raw_latex_log": raw}
        with open(paper / "final_paper.pdf", "wb") as fh:
            fh.write(b"%PDF-1.5")
        (paper / "final_paper.log").write_text("", encoding="utf-8")
        return {"success": True, "pdf_path": str(paper / "final_paper.pdf"), "errors": [], "log": ["Step 1"]}

    monkeypatch.setattr(tool, "_compile_latex_to_pdf", pdflatex)
    result = json.loads(tool.forward("paper_workspace/final_paper.tex"))
    assert result["success"] and len(seen) == 3
    assert (paper / "results.tex").read_text(encoding="utf-8") == (
        "\\section{Results}\\label{sec:results}\nSelf-supervised models \\cite{liu2025} use the "
        "\\ensuremath{\\ell}1 norm.\n")
    assert "  title = {Self-Supervised Learning at -5 dB},\n" in (paper / "references.bib").read_text(encoding="utf-8")
    fixes = "\n".join(result["fixes_applied"])
    assert "results.tex: U+2010 cannot be printed by pdflatex; replaced by '-'" in fixes
    assert "references.bib: U+2212 cannot be printed by pdflatex; replaced by '-'" in fixes
    assert "results.tex: U+2113 cannot be printed by pdflatex; replaced by '\\ensuremath{\\ell}'" in fixes
    # an error of another kind is left to the agent, as before
    (paper / "results.tex").write_text(source.replace("\u2010", "-").replace("\u2113\u2081", "l1") + "\\oops\n",
                                       encoding="utf-8")
    reports.extend(["! Undefined control sequence.\nl.3 \\oops"] * 4)
    failed = json.loads(tool.forward("paper_workspace/final_paper.tex"))
    assert failed["success"] is False and not any("cannot be printed" in fix for fix in failed.get("fixes_applied", []))


def test_an_error_in_the_bibliography_is_named_as_one(tmp_path):
    from freephdlabor.toolkits.writeup.latex_compiler_tool import LaTeXCompilerTool
    paper = tmp_path / "paper_workspace"
    paper.mkdir()
    (paper / "final_paper.tex").write_text("\\documentclass{article}", encoding="utf-8")
    raw = ("(./final_paper.tex (/usr/share/texlive/texmf-dist/tex/latex/base/article.cls)\n(./results.tex) "
           "(./final_paper.bbl\nUnderfull \\hbox (badness 10000) in paragraph at lines 4--8\n"
           "! Misplaced alignment tab character &.\nl.12 \\newblock Vision &\n                        Language.\n")
    failed = {"success": False, "error": "LaTeX compilation failed after all attempts", "pdf_path": None,
              "compilation_errors": ["! Misplaced alignment tab character &."], "raw_latex_log": raw}
    tool = LaTeXCompilerTool(working_dir=str(tmp_path))
    tool._compile = lambda *args, **kwargs: json.dumps(failed)
    advice = json.loads(tool.forward("paper_workspace/final_paper.tex"))["how_to_read_it"]
    assert "the fault is in an entry of references.bib, not in a section file" in advice and "replace_text" in advice
    # the .bbl file was read and closed, and the error is in a file opened after it
    later = dict(failed, raw_latex_log=raw.replace("(./final_paper.bbl\n", "(./final_paper.bbl)\n(./appendix.tex\n"))
    tool._compile = lambda *args, **kwargs: json.dumps(later)
    assert "Fix that line in the section file" in json.loads(tool.forward("paper_workspace/final_paper.tex"))["how_to_read_it"]


@pytest.mark.parametrize("text, expected", [
    ("as shown by \\citeauthor{nope} (\\citeyear{nope})", "as shown by earlier work"),
    ("(\\citealp{nope}; \\citealp{known})", "(\\citealp{known})"),
    ("(\\citealp{known}; \\citealp{nope})", "(\\citealp{known})"),
    ("(\\citealp{known}; \\citealp{nope}; \\citealp{other})", "(\\citealp{known}; \\citealp{other})"),
    ("ResNets (\\cite{nope}) are used.", "ResNets are used."),
    ("Calibration \\citep{Known}.", "Calibration \\citep{known}."),          # the section writer's check dropped it
    ("Both \\cite{Known,known} agree.", "Both \\cite{known} agree."),
])
def test_a_removed_citation_leaves_no_empty_brackets(text, expected):
    known = {"known", "other"}
    assert pw.repair_citations(text, known)[0] == expected and pw.clean_citations(text, known)[0] == expected


@pytest.mark.parametrize("text, expected", [
    ("As Subsection~\\ref{sec:setup} explains, we use two seeds.", "As the corresponding section explains, we use two seeds."),
    ("\\caption{Results (cf. Table~\\ref{tab:other}).}", "\\caption{Results (cf. the table).}"),
    ("as shown (\\ref{nolabel}).", "as shown."),
    ("Subsection~\\ref{sec:Methods} has the setup.", "Subsection~\\ref{sec:methods} has the setup."),
])
def test_a_repaired_reference_reads_as_a_sentence(text, expected):
    assert pw.repair_references(text, {"sec:methods"})[0] == expected


def test_math_commands_keep_their_backslashes_too():
    from freephdlabor.toolkits.general_tools.file_editing.file_editing_tools import restore_latex_backslashes as restore
    mangled = "if $a \neq b$ and $x \to y$ then $\tanh(x) \notin S$ and $a \not= b$"
    assert mangled.count("\n") == 3 and mangled.count("\t") == 2      # what Python makes of it without the r prefix
    assert restore(mangled) == r"if $a \neq b$ and $x \to y$ then $\tanh(x) \notin S$ and $a \not= b$"
    untouched = "as shown in\neq. (3) and\neq~(4)\nu is a letter\n\tother words\n\ttop of the page"
    assert restore(untouched) == untouched                             # text that only looks like one stays


def test_the_launcher_runs_the_open_stages_whether_or_not_the_manager_ended_well(tmp_path, monkeypatch, capsys):
    """The end of the launcher, run: the manager's run, then the stages code can still run, then the memory
    (saved only after a run that did not fail)."""
    import queue

    import litellm

    import freephdlabor.interaction.callback_tools as callback_tools
    import freephdlabor.utils as utils
    import launch_multiagent
    calls = []

    class Manager:
        def __init__(self, fails):
            self.fails = fails

        def run(self, task):
            calls.append("run")
            if self.fails:
                raise RuntimeError("the manager's model did not answer")
            return "The paper is written."

        def finish_pipeline_by_code(self):
            calls.append("finish")
            return [("reviewer_agent", "## REVIEW STATUS\n- Review saved: reviewer_agent/review_report.md")]

    monkeypatch.setattr(callback_tools, "setup_user_input_socket", lambda host, port: queue.Queue())
    monkeypatch.setattr(utils, "save_agent_memory", lambda manager: calls.append("save"))
    monkeypatch.setattr(litellm, "completion", litellm.completion)      # main() wraps it; put back afterwards
    monkeypatch.setattr(litellm, "drop_params", litellm.drop_params)
    for fails, code, expected in ((True, 1, ["run", "finish"]), (False, 0, ["run", "finish", "save"])):
        calls.clear()
        monkeypatch.setattr(utils, "initialize_agent_system", lambda **kwargs: Manager(fails))
        monkeypatch.setattr(sys, "argv", ["launch_multiagent.py", "--no-log-redirect", "--profile", "dev",
                                          "--workspace", str(tmp_path / f"run{code}"), "--task", "Does it help?"])
        saved = dict(os.environ)
        try:
            assert launch_multiagent.main() == code
        finally:
            os.environ.clear()
            os.environ.update(saved)
        assert calls == expected
        printed = capsys.readouterr().out
        assert "Stages run by code after the manager's run ended: reviewer_agent" in printed
        assert "Review saved: reviewer_agent/review_report.md" in printed


# ---- 13. found by a third independent review of the changes ----------------------------------------------------------

def test_an_error_before_any_bibliography_is_not_blamed_on_references_bib(tmp_path):
    """The first pass prints "No file final_paper.bbl." when there is no bibliography yet. Read as the .bbl
    being open, every error of that pass sent the agent to references.bib, for a list left open in a section."""
    from freephdlabor.toolkits.writeup.latex_compiler_tool import LaTeXCompilerTool
    paper = tmp_path / "paper_workspace"
    paper.mkdir()
    (paper / "final_paper.tex").write_text("\\documentclass{article}", encoding="utf-8")
    raw = ("(./final_paper.tex (/usr/share/texlive/texmf-dist/tex/latex/base/article.cls)\n(./final_paper.aux)\n"
           "(./results.tex)\nNo file final_paper.bbl.\n\n"
           "! LaTeX Error: \\begin{itemize} on input line 3 ended by \\end{document}.\n\nl.57 \\end{document}\n")
    failed = {"success": False, "error": "LaTeX compilation failed after all attempts", "pdf_path": None,
              "compilation_errors": ["! LaTeX Error: \\begin{itemize} on input line 3 ended by \\end{document}."],
              "raw_latex_log": raw}
    tool = LaTeXCompilerTool(working_dir=str(tmp_path))
    tool._compile = lambda *args, **kwargs: json.dumps(failed)
    advice = json.loads(tool.forward("paper_workspace/final_paper.tex"))["how_to_read_it"]
    assert "Fix that line in the section file" in advice and "references.bib" not in advice
    in_the_bibliography = LaTeXCompilerTool._error_is_in_the_bibliography
    assert in_the_bibliography(raw.split("\n")[:5]) is False
    # the text of a paragraph shown with an "Underfull" report has a ")" that closes no file
    shown = ["(./final_paper.tex (./results.tex) (./final_paper.bbl",
             "Underfull \\hbox (badness 1348) in paragraph at lines 12--16",
             "[]\\OT1/ptm/m/n/10 2017). On cal-i-bra-tion of mod-ern neu-ral net-works.", " []", ""]
    assert in_the_bibliography(shown) is True
    assert in_the_bibliography(shown + [")", "(./appendix.tex"]) is False
    # pdflatex breaks its lines after 79 characters, also inside a file name
    first = "x" * 66 + " (./final_pap"
    assert len(first) == 79 and in_the_bibliography([first, "er.bbl", "[]"]) is True


@pytest.mark.parametrize("written", [
    # rows of a table: "mid" after the line break is the next row, not "\nmid"
    "\\begin{tabular}{lcc}\n\\toprule\nlevel & acc & ece \\\\\n\\midrule\nlow & 0.61 & 0.04 \\\\\nmid & 0.66 & 0.05 \\\\\n"
    "high & 0.68 & 0.07 \\\\\n\\bottomrule\n\\end{tabular}\n",
    "Features from early layers are generic, while\nmid-level features are task specific and\nnot transferable.\n",
    "as given in\neq 3 and in\neq. (4) and\neq~5\n",
    "We were\n\table to reproduce it.\n\tto be sure, we ran it twice.\n\top-1 accuracy\n",
    "values\nleq 3 or\ngeq 4, and the\not so\notin\n",
    "Weaknesses: the claims are\nnot supported; the model is\nmid-sized. See\neq. 2.\n",
    "the price is \\$5 and\neq 3 holds; an abbreviation:\n\text and a\n\tag of its own\n",
])
def test_text_after_a_line_break_or_a_tab_is_not_made_a_command(written, tmp_path):
    """A real line break stands before words too. "\nmid" took the line break out of a table row and gave
    "Missing $ inserted" on a row the agent had written correctly; writing the row again did the same."""
    from freephdlabor.toolkits.general_tools.file_editing.file_editing_tools import (CreateFileWithContent,
                                                                                      restore_latex_backslashes)
    assert restore_latex_backslashes(written) == written
    CreateFileWithContent(working_dir=str(tmp_path)).forward("table.tex", written)
    assert (tmp_path / "table.tex").read_bytes().decode("utf-8").replace("\r\n", "\n") == written


def test_a_short_command_of_formulas_is_restored_only_in_a_formula():
    from freephdlabor.toolkits.general_tools.file_editing.file_editing_tools import restore_latex_backslashes as restore
    assert restore("with $x^\top y \neq 0$ and $$a \to b$$ here") == r"with $x^\top y \neq 0$ and $$a \to b$$ here"
    displayed = "\begin{equation}\n a \neq b \to c\n\\end{equation}\nand \\[ x \not= y \\]"
    assert restore(displayed) == "\\begin{equation}\n a \\neq b \\to c\n\\end{equation}\nand \\[ x \\not= y \\]"
    # after the formula has ended the same letters are text again, and "\\[2pt]" ends a row, it opens no formula
    assert restore("$a$ and\neq 3") == "$a$ and\neq 3"
    row = "a & b \\\\[2pt]\not a formula\n"
    assert restore(row) == row
    # commands that take an argument are restored before "{" only
    assert restore("\text{acc} and \tag{1}") == r"\text{acc} and \tag{1}"


def test_a_character_without_a_plain_form_is_left_for_the_agent(tmp_path, monkeypatch):
    """Taken out, "p ≪ 0.05" became "p 0.05" and "Nguyễn" became "Nguyn", and the paper compiled: nothing said
    that its text had changed. A symbol is written as its command and a letter keeps its base letter; a
    character that has neither is left, and the agent is told which one it is."""
    source = ("\\section{Results}\\label{sec:results}\nHere p \u226a 0.05, x \u2208 S, and the rate is \u223c 0.5 "
              "\\cite{liu2025}. Zero\u200bwidth. The \u5b9e\u9a8c is done.\n")
    paper = _latex_paper(tmp_path, results=source)
    (paper / "references.bib").write_text(
        "@misc{liu2025,\n  title = {A Study},\n  author = {Nguy\u1ec5n, V\u0103n and \u0110\u1ed7, A.},\n  year = {2025},\n}\n",
        encoding="utf-8")
    tool, _ = _compiler(tmp_path, monkeypatch)
    points = ["226A", "2208", "223C", "200B", "1EC5", "0103", "0110", "1ED7", "5B9E"]
    report = "\n".join(f"! LaTeX Error: Unicode character X (U+{point})\n               not set up for use with LaTeX."
                       for point in points) + "\n\nl.2 Here p"

    def pdflatex(path):
        return {"success": False, "pdf_path": None, "errors": [report.split("\n")[0]], "log": ["Step 1"],
                "raw_latex_log": report if "\u226a" in (paper / "results.tex").read_text(encoding="utf-8") else
                "! LaTeX Error: Unicode character \u5b9e (U+5B9E)\n               not set up for use with LaTeX.\n\n"
                "l.2 ...The \u5b9e"}

    monkeypatch.setattr(tool, "_compile_latex_to_pdf", pdflatex)
    result = json.loads(tool.forward("paper_workspace/final_paper.tex"))
    assert result["success"] is False
    assert (paper / "results.tex").read_text(encoding="utf-8") == (
        "\\section{Results}\\label{sec:results}\nHere p \\ensuremath{\\ll} 0.05, x \\ensuremath{\\in} S, and the rate is "
        "\\ensuremath{\\sim} 0.5 \\cite{liu2025}. Zerowidth. The \u5b9e\u9a8c is done.\n")
    assert "  author = {Nguyen, Van and Do, A.},\n" in (paper / "references.bib").read_text(encoding="utf-8")
    fixes = "\n".join(result["fixes_applied"])
    assert "results.tex: U+226A cannot be printed by pdflatex; replaced by '\\ensuremath{\\ll}'" in fixes
    assert "results.tex: U+200B cannot be printed by pdflatex; removed (it shows nothing by itself)" in fixes
    assert "references.bib: U+1EC5 cannot be printed by pdflatex; replaced by 'e'" in fixes
    assert "U+5B9E" not in fixes and "left out" not in fixes
    advice = result["how_to_read_it"]
    assert "cannot print the character U+5B9E" in advice and "replace_text" in advice and "search_keyword" in advice


@pytest.mark.parametrize("character, written", [
    ("\u2208", "\\ensuremath{\\in}"), ("\u2206", "\\ensuremath{\\Delta}"), ("\u2113", "\\ensuremath{\\ell}"),
    ("\U0001d53c", "\\ensuremath{\\mathbb{E}}"), ("\u2010", "-"), ("\u2212", "-"), ("\u2003", " "), ("\ufb01", "fi"),
    ("\u00bd", "1/2"), ("\uff0c", ","), ("\u2081", "1"), ("\u1ec5", "e"), ("\u0151", "o"), ("\u0110", "D"),
    ("\u200b", ""), ("\ufeff", ""), ("\u0301", ""), ("\u5b9e", None), ("\u0436", None), ("\U0001f600", None),
    ("\u2a01", None),
])
def test_what_stands_for_a_character_pdflatex_cannot_print(character, written):
    from freephdlabor.toolkits.writeup.latex_compiler_tool import LaTeXCompilerTool
    assert LaTeXCompilerTool._printable_form(character) == written


@pytest.mark.parametrize("text, expected, removed", [
    # the end of the figure is in a comment that the "%" of its own caption began: the next lines are the section's
    ("Text A.\n\\begin{figure}\\includegraphics{a.png}\\caption{5% better}\\end{figure}\nText B stays.\n\nPara C stays.\n",
     "Text A.\nText B stays.\n\nPara C stays.\n", 1),
    ("A.\n\\begin{figure}\n\\includegraphics{a.png}\n% \\end{figure}\n\nRest of the section.\n",
     "A.\n\nRest of the section.\n", 1),
    # an end written with a space, and one with its brace missing
    ("A.\n\\begin{figure}\n\\includegraphics{a.png}\n\\caption{A}\n\\end {figure}\n\nRest of the section.\n",
     "A.\n\nRest of the section.\n", 1),
    ("A.\n\\begin{figure}\n\\includegraphics{a.png}\n\\caption{A}\n\\end{figure\n\nRest of the section.\n\nMore.\n",
     "A.\n\n\nRest of the section.\n\nMore.\n", 1),
    # a figure without an end, then paragraphs, then a complete figure: the paragraphs stay
    ("Intro.\n\\begin{figure}[h]\n\\includegraphics{a.png}\n\\caption{A}\n\nParagraph one with results 0.93.\n\n"
     "Paragraph two.\n\\begin{figure}\n\\includegraphics{b.png}\n\\end{figure}\nTail.\n",
     "Intro.\n\n\nParagraph one with results 0.93.\n\nParagraph two.\nTail.\n", 2),
    # a table set in a figure environment is the section's table
    ("Before.\n\\begin{figure}\n\\begin{tabular}{cc}\nAcc & 0.93 \\\\\n\\end{tabular}\n\\caption{Results}\\label{tab:r}\n"
     "\\end{figure}\nAfter.\n",
     "Before.\n\\begin{table}\n\\begin{tabular}{cc}\nAcc & 0.93 \\\\\n\\end{tabular}\n\\caption{Results}\\label{tab:r}\n"
     "\\end{table}\nAfter.\n", 0),
    ("\\begin{figure*}[t]\n\\centering\n\\begin{tabular}{l}a\\\\\\end{tabular}\n\\end{figure*}\n",
     "\\begin{table*}[t]\n\\centering\n\\begin{tabular}{l}a\\\\\\end{tabular}\n\\end{table*}\n", 0),
    # the command named in a sentence, with a label of a figure far below it
    ("See \\begin{figure} which we do not use.\n\nPara two.\n\nPara three with \\label{fig:x} mention.\n",
     "See  which we do not use.\n\nPara two.\n\nPara three with \\label{fig:x} mention.\n", 0),
])
def test_removing_a_figure_does_not_take_the_text_after_it(text, expected, removed):
    assert pw.strip_figures(text) == (expected, removed)
