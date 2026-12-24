"""Second pass over the thirteenth V100 run (2026-12-21 12:06). With the compilation fixed, three more things in
that log would have spoiled the next run:

* the paper's sections were written from two to four qualitative sentences. The section generator never saw the
  table of results, the script or the plots, cited keys that are not in references.bib, and looked for figures
  in a folder nothing creates;
* prompts reached the model's context limit (32,126, 31,825 and 32,270 of 32,768 tokens) while the monitor
  estimated about 24,000: it did not count the system prompt or the step that had just ended;
* the resource agent wrote its final answer in the same code block as its searches ("21 entries, 93.2% accuracy,
  ECE 0.12"; on disk: 12 entries, accuracy 0.67 to 0.70).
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
from test_twelfth_run_fixes import _Model, _resource_agent, make_experiment  # noqa: E402

# The table the thirteenth run's script printed (shortened to three rows and one mean).
TABLE = (
    "epsilon seed accuracy ece\n"
    "0.00 0 0.6841 0.012071\n"
    "0.00 1 0.6681 0.014436\n"
    "0.20 0 0.6967 0.191986\n"
    "mean epsilon=0.00 accuracy 0.67610 ece 0.013254"
)
SCRIPT = "import torch\nLR = 0.01\nEPOCHS = 10\nprint('epsilon seed accuracy ece')"
BIB = "@article{muller2019when,\n title={When Does Label Smoothing Help?},\n author={Muller},\n year={2019}\n}\n"


class _Writer:
    """Stands in for the section-writing model: returns the given texts in order, keeps the prompts."""

    def __init__(self, *answers):
        self.answers, self.prompts = list(answers), []

    def generate(self, messages, **kwargs):
        first = messages[0]
        content = first["content"] if isinstance(first, dict) else first.content
        if isinstance(content, list):
            content = "".join(part.get("text", "") for part in content)
        self.prompts.append(str(content))
        return types.SimpleNamespace(content=self.answers.pop(0))


def _workspace(tmp_path, bib=BIB):
    """A workspace after experimentation and resource preparation: experiment linked, bibliography written."""
    exp = make_experiment(tmp_path)
    summary_path = os.path.join(exp, "logs", "0-run", "research_summary.json")
    with open(summary_path, encoding="utf-8") as fh:
        summary = json.load(fh)
    summary["best node"]["output_tail"] = TABLE
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh)
    with open(os.path.join(exp, "logs", "best_code.py"), "w", encoding="utf-8") as fh:
        fh.write(SCRIPT)
    assert pw.prepare_paper_workspace(str(tmp_path))["ready"]
    if bib is not None:
        with open(tmp_path / "paper_workspace" / "references.bib", "w", encoding="utf-8") as fh:
            fh.write(bib)
    return exp


def _generator(tmp_path, *answers):
    from freephdlabor.toolkits.writeup.latex_generator_tool import LaTeXGeneratorTool
    tool = LaTeXGeneratorTool(model=None, working_dir=str(tmp_path))
    tool.model = _Writer(*answers)
    return tool


def _section(tmp_path, name):
    return open(tmp_path / "paper_workspace" / f"{name}.tex", encoding="utf-8").read()


# ---- 1. the paper is written from the experiment ------------------------------------------------------------------

def test_facts_are_read_from_the_experiment(tmp_path):
    _workspace(tmp_path)
    facts = pw.paper_facts(str(tmp_path))
    assert facts["script_output"] == TABLE and facts["code"] == SCRIPT
    assert facts["title"] == "Label smoothing"
    # paths as pdflatex needs them: relative to paper_workspace/, where final_paper.tex is compiled
    assert [f["path"] for f in facts["figures"]] == ["experiment_data/figures/accuracy_ece_plot.png"]
    assert os.path.isfile(tmp_path / "paper_workspace" / facts["figures"][0]["path"])

    results = pw.facts_text(facts, "results")
    assert TABLE in results and "experiment_data/figures/accuracy_ece_plot.png" in results
    assert SCRIPT not in results                      # the script goes to the methods section only
    assert SCRIPT in pw.facts_text(facts, "methods")


def test_no_facts_without_results(tmp_path):
    assert pw.paper_facts(str(tmp_path)) is None
    make_experiment(tmp_path, results=False)
    pw.prepare_paper_workspace(str(tmp_path))
    assert pw.paper_facts(str(tmp_path)) is None


@pytest.mark.parametrize("text, expected", [
    ("Accuracy was 0.6841 and ECE 0.012071.", []),
    ("Accuracy was 0.684 (68.4\\%) and ECE 0.19.", []),                 # rounded, and as a percentage
    ("We reach 93.2\\% accuracy with ECE 0.12.", ["93.2", "0.12"]),      # the run's invented numbers
    ("ECE rose by 0.18.", ["0.18"]),                                     # the model's own arithmetic
    ("Trained for 10 epochs on 50000 images in 2019.", []),              # whole numbers are not checked
    ("An improvement of 5\\% was seen.", ["5"]),                         # ... unless they are percentages
    ("\\includegraphics[width=0.9\\linewidth]{a.png} see \\ref{fig:a1.5} % old 0.555", []),
    ("The learning rate was 0.01.", []),                                 # from the script
])
def test_numbers_are_checked_against_the_material(text, expected):
    assert pw.unsupported_numbers(text, [TABLE, SCRIPT]) == expected


def test_citation_keys_not_in_the_bibliography_are_removed():
    text = "Shown before~\\cite{he2016deep}, see \\citep[p.~3]{muller2019when, guo2017calibration} and \\cite{a,b}."
    cleaned, removed = pw.clean_citations(text, ["muller2019when"])
    assert cleaned == "Shown before, see \\citep[p.~3]{muller2019when} and."
    assert removed == ["he2016deep", "guo2017calibration", "a", "b"]


def test_section_is_written_from_the_experiment(tmp_path):
    """The writer is shown the printed table, the real citation keys and the figure; the agent passes no numbers."""
    _workspace(tmp_path)
    tool = _generator(tmp_path, "\\section{Results}\nAccuracy was 0.6841 at epsilon 0.00 \\cite{muller2019when}.")
    out = json.loads(tool.forward("results", "Say that smoothing raised the calibration error."))

    prompt = tool.model.prompts[0]
    assert TABLE in prompt and "muller2019when: When Does Label Smoothing Help?" in prompt
    assert "experiment_data/figures/accuracy_ece_plot.png" in prompt
    assert "Say that smoothing raised the calibration error." in prompt
    assert len(tool.model.prompts) == 1 and "numbers_not_in_experiment_output" not in out

    text = _section(tmp_path, "results")
    assert text.startswith("\\section{Results}\\label{sec:results}") and "\\cite{muller2019when}" in text
    # the experiment's figure is in the results section although the writer included none
    assert "\\includegraphics[width=\\linewidth]{experiment_data/figures/accuracy_ece_plot.png}" in text
    assert "\\label{fig:accuracy_ece_plot}" in text
    assert out["figures_added_by_code"] == out["figures_included"] == ["experiment_data/figures/accuracy_ece_plot.png"]


def test_bibliography_written_after_start_is_seen(tmp_path):
    """The tool is created when the program starts; references.bib is written an hour later."""
    _workspace(tmp_path, bib=None)
    tool = _generator(tmp_path, "\\section{Introduction}\nKnown \\cite{muller2019when}.")
    with open(tmp_path / "paper_workspace" / "references.bib", "w", encoding="utf-8") as fh:
        fh.write(BIB)
    out = json.loads(tool.forward("introduction", "Motivate the question."))
    assert "muller2019when" in tool.model.prompts[0]
    assert "\\cite{muller2019when}" in _section(tmp_path, "introduction")
    assert "citation_keys_removed_not_in_references_bib" not in out


def test_invented_content_is_rewritten_once_then_reported(tmp_path):
    _workspace(tmp_path)
    invented = (
        "```latex\n\\documentclass{article}\n\\section{Results}\nWe reach 93.2\\% accuracy \\cite{he2016deep}.\n"
        "\\begin{figure}\n\\includegraphics{figures/made_up.png}\n\\caption{Invented.}\n\\end{figure}\n```"
    )
    # second attempt: one number still wrong, an unknown key and a placeholder citation
    second = "<think>plan</think>\\section{Results}\nAccuracy 0.6841, ECE 0.12 \\cite{muller2019when,he2016deep} [cite: guo]."
    tool = _generator(tmp_path, invented, second)
    out = json.loads(tool.forward("results", "Report the accuracy of 93.2%."))   # a number typed by the agent

    assert len(tool.model.prompts) == 2
    assert "REJECTED" in tool.model.prompts[1] and "93.2" in tool.model.prompts[1]
    text = _section(tmp_path, "results")
    assert "93.2" not in text and "made_up" not in text and "he2016deep" not in text
    assert "<think>" not in text and "[cite" not in text and "documentclass" not in text
    assert "\\cite{muller2019when}" in text
    # what could not be repaired is reported to the agent, with what to do
    assert out["numbers_not_in_experiment_output"] == ["0.12"]
    assert "replace_text" in out["action_required"]
    assert out["citation_keys_removed_not_in_references_bib"] == ["he2016deep"]


def test_section_without_an_experiment_says_so(tmp_path):
    tool = _generator(tmp_path, "\\section{Results}\nNothing was measured.")
    out = json.loads(tool.forward("results", "Describe the results."))
    assert "No experiment results were found" in out["warning"]
    assert "No experiment results were found on disk" in tool.model.prompts[0]


def test_abstract_and_other_sections_get_their_frame(tmp_path):
    _workspace(tmp_path)
    tool = _generator(tmp_path, "We test label smoothing.", "Smoothing raised ECE.")
    tool.forward("abstract", "Summarise.")
    tool.forward("discussion", "Interpret.")
    assert _section(tmp_path, "abstract").startswith("\\begin{abstract}")
    assert _section(tmp_path, "discussion").startswith("\\section{Discussion}\\label{sec:discussion}")
    assert "includegraphics" not in _section(tmp_path, "discussion")   # figures go to the results section


def test_repeated_sentences_are_removed(tmp_path):
    """What qwen3:4b-instruct wrote for the methods section on the laptop: eight sentences, then a loop."""
    loop = ("The ECE is measured using the function defined in the script, which computes it from confidences. "
            "The script does not use any other metric or evaluation. ")
    written = ("\\section{Methods}\nThe experiment uses the CIFAR-10 dataset and a small CNN with two layers. "
               + loop * 25 + "The ECE is measured using the")
    _workspace(tmp_path)
    tool = _generator(tmp_path, written)
    out = json.loads(tool.forward("methods", "Describe the setup."))
    text = _section(tmp_path, "methods")
    assert out["repeated_sentences_removed"] == 48
    assert text.count("The script does not use any other metric") == 1
    assert text.rstrip().endswith("any other metric or evaluation.")          # the cut-off fragment is gone
    # the second attempt's loop: sentences that differ only in their last words
    topics = ["adversarial examples", "input noise", "unseen classes", "noisy labels", "domain shifts", "video data"]
    varied = "A CNN is trained on CIFAR-10 for two epochs. " + " ".join(
        f"The script does not include any analysis of the model's performance on {topic}." for topic in topics
    ) + " The script"
    cleaned, removed = pw.drop_repeated_sentences(varied)
    assert removed == 4 and cleaned.count("The script does not include any analysis") == 2
    assert cleaned.rstrip().endswith("on input noise.")
    # ordinary prose is left alone
    prose = "We train a CNN. We then evaluate the model on the test set after training. We report accuracy and ECE.\n"
    assert pw.drop_repeated_sentences(prose) == (prose, 0)
    # a table is not prose: equal rows stay
    table = "\\begin{tabular}{ll}\n0.00 & 0.6841 \\\\\n0.00 & 0.6841 \\\\\n\\end{tabular}\nShort. Short.\n"
    assert pw.drop_repeated_sentences(table) == (table, 0)


def test_writer_is_told_what_it_does_not_know(tmp_path):
    """With only a title, the real model wrote that its result was "consistent with the findings in" a paper."""
    _workspace(tmp_path)
    tool = _generator(tmp_path, "\\section{Methods}\nA CNN.", "\\section{Discussion}\nMixed.")
    tool.forward("methods", "Describe.")
    tool.forward("discussion", "Interpret.")
    methods, discussion = tool.model.prompts
    assert "never state what a cited paper found" in methods
    assert "LIMITS OF THE RUN" in discussion and "LIMITS OF THE RUN" not in methods
    assert "stage 1_initial" not in methods


def test_section_names_the_main_document_can_include(tmp_path):
    """The agent calls the section "Methodology"; final_paper.tex includes methods.tex and only what exists."""
    _workspace(tmp_path)
    tool = _generator(tmp_path, "\\section{Methodology}\nA small CNN.", "\\section{Results}\nAccuracy 0.6841.")
    assert json.loads(tool.forward("Methodology", "Describe the setup."))["file_path"].endswith("methods.tex")
    tool.forward("results", "Report.")
    tool.forward("main_document", "Title: 'T'")
    text = open(tmp_path / "paper_workspace" / "final_paper.tex", encoding="utf-8").read()
    assert "\\input{methods}" in text and "\\input{results}" in text
    assert "\\input{discussion}" not in text and "\\input{abstract}" not in text


def test_title_comes_from_the_idea_when_none_is_given(tmp_path):
    _workspace(tmp_path)
    tool = _generator(tmp_path)
    tool.forward("main_document", "the complete paper")
    text = open(tmp_path / "paper_workspace" / "final_paper.tex", encoding="utf-8").read()
    assert "\\icmltitle{Label smoothing}" in text and "Research Paper Title" not in text


def test_writeup_instructions_match_the_tool():
    from freephdlabor.prompts.worker_rules import WORKER_OPERATING_RULES
    from freephdlabor.prompts.writeup_instructions import WRITEUP_INSTRUCTIONS
    own = WRITEUP_INSTRUCTIONS[len(WORKER_OPERATING_RULES):]
    assert len(own) < 5000                                   # was 12,400 characters
    assert "never type a result number from memory" in own
    assert "numbers_not_in_experiment_output" in own
    assert "Provide complete numerical data" not in own and "MANDATORY: Use `[cite:" not in own
    assert "Never edit `.sty`" in own


# ---- the finished paper is checked the way pdflatex reads it -----------------------------------------------------

def _paper(tmp_path, results_text):
    _workspace(tmp_path)
    pw.copy_latex_templates(str(tmp_path))
    body = "word " * 400
    tool = _generator(
        tmp_path,
        "We test label smoothing. " + body,
        "\\section{Introduction}\nKnown \\cite{muller2019when}. " + body,
        "\\section{Methods}\nA small CNN. " + body,
        "\\section{Results}\n" + results_text + " " + body,
        "\\section{Discussion}\nMixed. " + body,
        "\\section{Conclusion}\nDone. " + body,
    )
    for name in ("abstract", "introduction", "methods", "results", "discussion", "conclusion"):
        tool.forward(name, "Write it.")
    tool.forward("main_document", "Title: 'Label Smoothing and Calibration'")
    return tool


def test_quality_checks_accept_a_paper_made_from_the_experiment(tmp_path):
    """Before: no title found (\\icmltitle), figures and references.bib looked up in the wrong folder, and three
    figures demanded of an experiment that has one. A correct paper could not pass."""
    from freephdlabor.toolkits.writeup.latex_content_verification_tool import LaTeXContentVerificationTool
    _paper(tmp_path, "Accuracy was 0.6841.")
    with open(tmp_path / "paper_workspace" / "final_paper.pdf", "wb") as fh:
        fh.write(b"%PDF-1.5")
    result = json.loads(LaTeXContentVerificationTool(working_dir=str(tmp_path)).forward("paper_workspace/final_paper.tex"))
    quality, criteria = result["content_quality"], result["overall_assessment"]["criteria_breakdown"]
    assert quality["title"] == "Label Smoothing and Calibration" and criteria["has_proper_title"]
    assert quality["missing_figures"] == [] and quality["figure_count"] == 1 and criteria["sufficient_figures"]
    assert quality["missing_citations"] == [] and criteria["citation_coordination_valid"]
    assert result["section_analysis"]["methodology"]["found"]
    assert criteria["sufficient_content"]
    assert result["success"], result["recommendations"]


def test_paper_status_lists_numbers_the_experiment_did_not_produce(tmp_path):
    _paper(tmp_path, "Accuracy was 0.6841.")
    assert pw.paper_number_check(str(tmp_path)) == {}
    # the agent, or the reflection tool, edits a section afterwards
    with open(tmp_path / "paper_workspace" / "results.tex", "a", encoding="utf-8") as fh:
        fh.write("\nThe best model reaches 93.2\\% accuracy.\n")
    assert pw.paper_number_check(str(tmp_path)) == {"results.tex": ["93.2"]}

    from freephdlabor.agents.writeup_agent import WriteupAgent
    agent = WriteupAgent(model=_Model(), workspace_dir=str(tmp_path), name="writeup_agent", description="d",
                         enable_auto_compaction=False)
    with open(tmp_path / "paper_workspace" / "final_paper.pdf", "wb") as fh:
        fh.write(b"%PDF-1.5")
    status = agent.paper_status()
    assert "NOT in the experiment's output: results.tex: 93.2" in status
    assert "PAPER READY, EXCEPT FOR THE NUMBERS LISTED ABOVE" in status


# ---- 2. the prompt fits the model's window -------------------------------------------------------------------------

def _monitor(system_prompt, steps):
    from freephdlabor.agents.context_compaction import ContextMonitoringCallback
    monitor = ContextMonitoringCallback(model=None, token_threshold=24576)
    monitor.agent = types.SimpleNamespace(
        memory=types.SimpleNamespace(system_prompt=types.SimpleNamespace(system_prompt=system_prompt), steps=steps))
    return monitor


def _step(text, input_tokens=0, output=""):
    message = types.SimpleNamespace(content=text)
    return types.SimpleNamespace(to_messages=lambda: [message], observations=text, model_output=output,
                                 token_usage=types.SimpleNamespace(input_tokens=input_tokens))


def test_estimate_counts_the_system_prompt_and_the_step_that_just_ended():
    """Callbacks run before the step is added to memory; a 30,000-character compile log was not counted."""
    system_prompt, past, current = "s" * 34000, _step("p" * 17000), _step("c" * 30000)
    monitor = _monitor(system_prompt, [past])
    estimate = monitor._estimate_tokens_simple(current)
    assert estimate >= (34000 + 17000 + 30000) / 3.4           # all three parts
    assert estimate > monitor._estimate_tokens_simple(None) > 34000 / 3.4
    # a step that is already in memory is not counted twice
    assert _monitor(system_prompt, [past, current])._estimate_tokens_simple(current) == estimate


def test_estimate_uses_the_prompt_size_the_model_reported():
    """The model said this step's prompt had 30,000 tokens; the next one is that plus what the step added."""
    current = _step("o" * 6800, input_tokens=30000, output="x" * 3400)
    estimate = _monitor("short", [])._estimate_tokens_simple(current)
    assert estimate == 30000 + int((6800 + 3400) / 3.4)


def test_threshold_leaves_room_for_the_answer():
    from freephdlabor.agents import context_compaction as cc
    model = types.SimpleNamespace(model_id="m", kwargs={"context_limit": 32768, "max_tokens": 6144})
    # 32,768 - 6,144 for the answer - 3,000 for one more step; 75% of the window (24,576) was too close
    assert cc.calculate_safe_compaction_threshold(model) == 32768 - 6144 - cc.STEP_HEADROOM_TOKENS
    wrapped = types.SimpleNamespace(base_model=model)           # the logging wrapper around the model
    assert cc._reply_tokens(wrapped) == 6144
    unknown = types.SimpleNamespace(model_id="m", kwargs={"context_limit": 32768})
    assert cc.calculate_safe_compaction_threshold(unknown) == int(32768 * 0.75)


def test_failed_compilation_returns_the_error_not_the_whole_log(tmp_path):
    from freephdlabor.toolkits.writeup.latex_compiler_tool import LaTeXCompilerTool
    os.makedirs(tmp_path / "paper_workspace")
    with open(tmp_path / "paper_workspace" / "final_paper.tex", "w", encoding="utf-8") as fh:
        fh.write("\\documentclass{article}\\begin{document}x\\end{document}")
    noise = "\n".join(f"(/usr/share/texlive/texmf-dist/tex/latex/base/file{i}.sty)" for i in range(900))
    raw = noise + "\n! LaTeX Error: Command \\theHalgorithm already defined.\n\nl.25 \\newcommand{\\theHalgorithm}\n" + noise
    failed = json.dumps({"success": False, "error": "LaTeX compilation failed after all attempts", "pdf_path": None,
                         "compilation_errors": ["LaTeX Error: Command \\theHalgorithm already defined."] * 9,
                         "raw_latex_log": raw, "fixes_applied": [], "compilation_log": ["Step 1", noise]})
    tool = LaTeXCompilerTool(model=None, working_dir=str(tmp_path))
    tool._compile = lambda *args, **kwargs: failed
    text = tool.forward("paper_workspace/final_paper.tex")
    result = json.loads(text)

    assert len(raw) > 100_000 and len(text) < 4000              # was returned whole, on every attempt
    assert "raw_latex_log" not in result and "compilation_log" not in result
    assert "! LaTeX Error: Command \\theHalgorithm already defined." in result["first_error_in_log"]
    assert "l.25" in result["first_error_in_log"]
    assert len(result["compilation_errors"]) == 5 and result["more_errors"] == 4
    # nothing is lost: the complete output is in a file
    log_file = tmp_path / result["full_log_file"]
    assert raw in open(log_file, encoding="utf-8").read()
    assert tool.last_result["success"] is False


# ---- 3. the answer is written after the results -----------------------------------------------------------------

def test_calls_in_a_code_block():
    from freephdlabor.agents.base_research_agent import calls_in
    code = 'r = citation_search_tool(search_query="x")\nprint(r)\nif r:\n    final_answer("21 entries")'
    assert calls_in(code) == {"citation_search_tool", "print", "final_answer"}
    assert calls_in("this is not python (") == set()


def _fake_agent(code, tools=("citation_search_tool", "see_file", "final_answer"), managed=("writeup_agent",)):
    return types.SimpleNamespace(tools=dict.fromkeys(tools), managed_agents=dict.fromkeys(managed),
                                 _current_step=types.SimpleNamespace(code_action=code))


def test_answer_in_the_same_block_as_a_tool_call_is_refused():
    from freephdlabor.agents.base_research_agent import final_answer_alone
    together = 'print(citation_search_tool(search_query="x"))\nfinal_answer("21 entries, 93.2% accuracy, ECE 0.12")'
    with pytest.raises(ValueError) as refusal:
        final_answer_alone("21 entries", None, agent=_fake_agent(together))
    message = str(refusal.value)
    assert "citation_search_tool" in message and "NOT accepted" in message and "Do not run them again" in message
    # the same answer typed into a variable first, and the manager answering in the block that delegates
    via_variable = ('report = "The paper is complete and compiled without errors."\n'
                    'r = writeup_agent(task="write")\nfinal_answer(report)')
    with pytest.raises(ValueError):
        final_answer_alone("done", None, agent=_fake_agent(via_variable))
    with pytest.raises(ValueError):
        final_answer_alone("done", None, agent=_fake_agent(
            'r = see_file("a.txt")\nfinal_answer(f"The file was read and it confirms all results: {r}")'))


@pytest.mark.parametrize("code", [
    # typed answer, but no tool call in the block: the results were read in earlier steps
    'summary = "references.bib has 12 entries; 6 are on label smoothing."\nfinal_answer(summary)',
    # a result handed on: nothing in the answer was typed before the call ran
    'r = writeup_agent(task="write the paper about label smoothing on CIFAR-10")\nfinal_answer(r)',
    'final_answer(see_file("paper_workspace/structure_analysis.txt"))',
    'r = see_file("a.txt")\nfinal_answer("Result: " + r)',
])
def test_answers_that_are_not_typed_before_the_result_are_accepted(code):
    from freephdlabor.agents.base_research_agent import final_answer_alone
    assert final_answer_alone("x", None, agent=_fake_agent(code))


def test_check_needs_a_step():
    from freephdlabor.agents.base_research_agent import final_answer_alone
    assert final_answer_alone("x", None, agent=types.SimpleNamespace())


def test_resource_agent_must_answer_after_its_searches(tmp_path, monkeypatch):
    """The run's block: searches and the answer together. The answer is refused, the searches are kept."""
    make_experiment(tmp_path)
    search = ('print(citation_search_tool(search_query="label smoothing", max_results=2, '
              'bib_file="paper_workspace/references.bib"))')
    agent, model = _resource_agent(
        tmp_path, monkeypatch,
        search + '\nfinal_answer("references.bib has 21 entries. The CNN reaches 93.2% accuracy, ECE 0.12.")',
        'final_answer("references.bib has 1 entry, on label smoothing.")',
    )
    report = agent("Organize experimental resources for paper writing.")

    assert len(model.prompts) == 2
    assert "same code block as citation_search_tool" in model.prompts[1]
    assert "muller2019" in model.prompts[1]                     # the search result is in front of the model
    assert "references.bib has 1 entry" in report and "93.2" not in report
    assert pw.bibliography_entries(str(tmp_path)) == 1          # the search ran once, not again


def test_every_agent_has_the_check():
    from freephdlabor.agents.base_research_agent import final_answer_alone
    from freephdlabor.agents.writeup_agent import WriteupAgent
    agent = WriteupAgent(model=_Model(), workspace_dir=None, name="writeup_agent", description="d",
                         enable_auto_compaction=False)
    assert agent.final_answer_checks[0] is final_answer_alone
