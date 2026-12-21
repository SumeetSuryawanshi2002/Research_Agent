"""Regressions from the sixth V100 run (2026-12-09, topic "what causes pneumonia"): the WriteupAgent ran 142
steps without a final answer. Same failing block 25 times (indexing a JSON string), compile->fix->compile 40 times
(replacing the text "\\u03b1" instead of the character), the verifier counting 0 chars because the sections live in
\\input files, a double-encoded working_idea.json, references.bib written one character per line, paper_workspace
created as a file, and the experiment runner dying on a missing pypdf."""

import json
import os
import sys
import types

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import freephdlabor.utils  # noqa: E402,F401  (package import order)


# ---------------------------------------------------------------------------------------------------------------
# Loop guard
# ---------------------------------------------------------------------------------------------------------------
def _step(code, error=None, obs="Out: None"):
    return types.SimpleNamespace(code_action=code, error=error, observations=obs)


def test_loop_guard_ignores_renumbered_step_comments():
    from freephdlabor.agents.loop_guard import normalise_code
    a = "# Step 54: fix citations\nx = result['a']\nprint(x)"
    b = "# Step 55: fix citations\nx = result['a']\n\nprint(x)  "
    assert normalise_code(a) == normalise_code(b)


def test_loop_guard_stops_three_identical_failures_and_ends_the_run():
    from freephdlabor.agents.loop_guard import LoopGuardCallback
    guard = LoopGuardCallback(max_identical_failures=3)
    agent = types.SimpleNamespace(agent_name="writeup_agent", max_steps=150, step_number=54)
    err = RuntimeError("Could not index ... with 'content_quality': TypeError: string indices must be integers")
    s1 = _step("missing = verification_result['content_quality']['missing_citations']", error=err)
    guard(s1, agent=agent)
    assert "json.loads" in s1.observations            # hint on the first occurrence
    assert guard.tripped is None and agent.step_number == 54
    guard(_step("# Step 55\nmissing = verification_result['content_quality']['missing_citations']", error=err), agent=agent)
    assert guard.tripped is None
    s3 = _step("# Step 56\nmissing = verification_result['content_quality']['missing_citations']", error=err)
    guard(s3, agent=agent)
    assert guard.tripped and "3 times in a row" in guard.tripped
    assert "LOOP GUARD" in s3.observations
    assert agent.step_number == 150                   # run loop exits -> provide_final_answer()


def test_loop_guard_stops_compile_fix_compile_alternation():
    from freephdlabor.agents.loop_guard import LoopGuardCallback
    guard = LoopGuardCallback(max_repeats=4, window=10)
    agent = types.SimpleNamespace(agent_name="writeup_agent", max_steps=150, step_number=40)
    compile_code = "r = latex_compiler_tool(latex_file_path='final_paper.tex')\nprint(r)"
    for i in range(3):
        guard(_step(f"# Step {2*i}\n{compile_code}"), agent=agent)
        guard(_step(f"# Step {2*i+1}\nt = see_file(filename='s{i}.tex')\nmodify_file(filename='s{i}.tex', start_line=1, end_line=9, new_content=t)"), agent=agent)
    assert guard.tripped is None
    guard(_step(f"# Step 7\n{compile_code}"), agent=agent)
    assert guard.tripped and "4 times" in guard.tripped


def test_loop_guard_does_not_fire_on_varied_progress():
    from freephdlabor.agents.loop_guard import LoopGuardCallback
    guard = LoopGuardCallback()
    agent = types.SimpleNamespace(agent_name="x", max_steps=50, step_number=1)
    for i in range(12):
        guard(_step(f"r = latex_generator_tool(section_type='s{i}')\nprint(r)"), agent=agent)
        guard(types.SimpleNamespace(code_action=None), agent=agent)   # planning step: ignored
    assert guard.tripped is None and agent.step_number == 1


def test_base_agent_registers_the_loop_guard():
    import inspect
    from freephdlabor.agents import base_research_agent as bra
    src = inspect.getsource(bra.BaseResearchAgent.__init__)
    assert "LoopGuardCallback()" in src and "enable_loop_guard" in src


# ---------------------------------------------------------------------------------------------------------------
# LaTeX tools
# ---------------------------------------------------------------------------------------------------------------
def test_verifier_counts_sections_from_input_files(tmp_path):
    from freephdlabor.toolkits.writeup.latex_content_verification_tool import LaTeXContentVerificationTool
    ws = tmp_path / "paper_workspace"
    ws.mkdir()
    (ws / "final_paper.tex").write_text(
        "\\documentclass{article}\\title{Gut-lung axis}\\begin{document}\\input{abstract}\\input{introduction}"
        "\\input{results}\\end{document}", encoding="utf-8")
    (ws / "abstract.tex").write_text("\\begin{abstract}" + "Pneumonia and the gut microbiome. " * 20 + "\\end{abstract}", encoding="utf-8")
    (ws / "introduction.tex").write_text("\\section{Introduction}" + "Background sentence here. " * 40, encoding="utf-8")
    # results.tex deliberately missing
    tool = LaTeXContentVerificationTool(working_dir=str(tmp_path))
    out = json.loads(tool.forward("paper_workspace/final_paper.tex"))
    secs = out["section_analysis"]
    assert secs["abstract"]["found"] and secs["introduction"]["found"]
    assert secs["total_content_chars"] > 1000
    assert secs["input_files_missing"] == ["results.tex"]
    assert any("results.tex" in r and "missing" in r.lower() for r in out["recommendations"])


def test_compiler_replaces_unicode_and_comments_out_missing_figures(tmp_path):
    from freephdlabor.toolkits.writeup.latex_compiler_tool import LaTeXCompilerTool
    main = tmp_path / "final_paper.tex"
    main.write_text("\\begin{document}\\input{results}\\end{document}", encoding="utf-8")
    (tmp_path / "results.tex").write_text(
        "changes in α- and β-diversity, NF-κB – see “quotes”\n"
        "\\includegraphics[width=\\linewidth]{figures/microbiota_shifts.png}\n"
        "\\includegraphics{figures/present}\n", encoding="utf-8")
    (tmp_path / "figures").mkdir()
    (tmp_path / "figures" / "present.png").write_bytes(b"png")
    tool = LaTeXCompilerTool(working_dir=str(tmp_path))
    changed, fixes = tool._fix_unicode_and_missing_graphics(str(main))
    text = (tmp_path / "results.tex").read_text(encoding="utf-8")
    assert changed
    assert "\\ensuremath{\\alpha}" in text and "\\ensuremath{\\beta}" in text and "\\ensuremath{\\kappa}" in text
    assert "--" in text and "``quotes''" in text
    assert "% MISSING FIGURE" in text and "microbiota_shifts" in text
    assert "\\includegraphics{figures/present}" in text          # existing figure untouched
    assert any("unicode" in f for f in fixes) and any("missing figure" in f for f in fixes)
    for ch in "αβκ–“”":
        assert ch not in text


# ---------------------------------------------------------------------------------------------------------------
# Idea hand-off and file tools
# ---------------------------------------------------------------------------------------------------------------
def test_idea_standardization_unwraps_double_encoded_json(monkeypatch):
    from freephdlabor.toolkits.idea_standardization_tool import IdeaStandardizationTool
    tool = IdeaStandardizationTool(model=None)
    seen = {}
    monkeypatch.setattr(tool, "_llm_based_conversion", lambda d: seen.update(d) or {"Name": "ok", "Title": "t", "Short Hypothesis": "h", "Abstract": "a", "Experiments": []})
    inner = {"Name": "gut_microbiome_pneumonia_study", "Title": "T", "Experiment": "E"}
    out = json.loads(tool.forward(json.dumps(json.dumps(inner, indent=2))))   # json.dumps() applied to a JSON string
    assert out[0]["Name"] == "ok" and seen["Name"] == "gut_microbiome_pneumonia_study"


def test_create_file_refuses_directory_names_and_bad_bib(tmp_path):
    from freephdlabor.toolkits.general_tools.file_editing.file_editing_tools import CreateFileWithContent
    tool = CreateFileWithContent(working_dir=str(tmp_path))
    msg = tool.forward("paper_workspace", "")
    assert msg.startswith("Error") and "directory" in msg
    assert not (tmp_path / "paper_workspace").exists()
    assert tool.forward("paper_workspace/structure_analysis.txt", "tree") == "File created successfully."
    assert (tmp_path / "paper_workspace").is_dir()
    assert tool.forward("paper_workspace/", "x").startswith("Error")

    json_blob = json.dumps({"search_query": "gut", "bibtex_entries": ["@article{a, title={T}}"]})
    msg = tool.forward("references.bib", "\n".join(json_blob))          # one char per line
    assert msg.startswith("Error") and "json.loads" in msg
    msg = tool.forward("references.bib", json_blob)                     # raw JSON
    assert msg.startswith("Error") and "BibTeX" in msg
    assert tool.forward("references.bib", "@article{a,\n title={T}\n}\n\n@misc{b, note={n}}") == "File created successfully."


def test_create_file_unwraps_double_encoded_working_idea(tmp_path):
    from freephdlabor.toolkits.general_tools.file_editing.file_editing_tools import CreateFileWithContent
    tool = CreateFileWithContent(working_dir=str(tmp_path))
    idea = {"Name": "n", "Implementation_Plan": ["a", "b"]}
    assert tool.forward("working_idea.json", json.dumps(json.dumps(idea))) == "File created successfully."
    assert json.loads((tmp_path / "working_idea.json").read_text(encoding="utf-8")) == idea
    # ordinary JSON and non-JSON text are written verbatim
    tool.forward("ok.json", json.dumps(idea))
    assert json.loads((tmp_path / "ok.json").read_text(encoding="utf-8")) == idea
    tool.forward("notes.json", "not json at all")
    assert (tmp_path / "notes.json").read_text(encoding="utf-8") == "not json at all"


# ---------------------------------------------------------------------------------------------------------------
# Dependencies and prompts
# ---------------------------------------------------------------------------------------------------------------
def test_experiment_runner_imports_are_declared():
    import tomllib
    with open(os.path.join(ROOT, "pyproject.toml"), "rb") as f:
        cfg = tomllib.load(f)
    extras = " ".join(cfg["project"]["optional-dependencies"]["experiments"]).lower()
    for pkg in ("pypdf", "pymupdf4llm", "tiktoken", "black"):
        assert pkg in extras, pkg


def test_prompts_carry_the_sixth_run_rules():
    from freephdlabor.prompts.manager_instructions import MANAGER_OPERATING_RULES
    from freephdlabor.prompts.worker_rules import WORKER_OPERATING_RULES
    from freephdlabor.prompts.ideation_instructions import IDEATION_OPERATING_RULES
    from freephdlabor.prompts import resource_preparation_instructions as rp
    assert "NO PAPER WITHOUT RESULTS" in MANAGER_OPERATING_RULES
    assert "json.loads(result)" in WORKER_OPERATING_RULES and "loop guard" in WORKER_OPERATING_RULES
    assert "COMPUTATIONAL ONLY" in IDEATION_OPERATING_RULES and "animals" in IDEATION_OPERATING_RULES
    src = rp.RESOURCE_PREPARATION_INSTRUCTIONS
    assert "/nfs/roberts" not in src
    # since the twelfth run the templates are copied by code, which reads the same setting
    import inspect
    from freephdlabor import paper_workspace
    assert "FREEPHDLABOR_LATEX_TEMPLATES" in inspect.getsource(paper_workspace.copy_latex_templates)


def test_launcher_exports_the_template_dir(monkeypatch):
    from freephdlabor import model_factory as mf
    env = mf.apply_profile_env({"executor": "local"})
    assert env["FREEPHDLABOR_LATEX_TEMPLATES"].endswith(os.path.join("toolkits", "writeup"))
    assert os.path.exists(os.path.join(env["FREEPHDLABOR_LATEX_TEMPLATES"], "icml2024.sty"))
