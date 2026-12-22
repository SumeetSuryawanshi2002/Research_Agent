"""Regressions from the fourteenth V100 run (2026-12-22). No experiment was run and the project ended after
eleven minutes with "no experiment results were produced":

* the experimentation agent's code model began with `from IdeaStandardizationTool import IdeaStandardizationTool`.
  Tools are functions, not modules; the import was refused, and the model concluded that "import restrictions on
  specialized tools" made the experiment impossible. It never called RunExperimentTool, tried
  `from final_answer import final_answer`, and after eight steps answered "Experiment analysis complete";
* that answer was accepted, and nothing told the manager that the agent had not even tried, so it did not retry.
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
from freephdlabor.interpreters.workspace_executor import WorkspacePythonExecutor, drop_tool_imports  # noqa: E402
from test_twelfth_run_fixes import _Model, make_experiment  # noqa: E402

TOOLS = {"IdeaStandardizationTool", "RunExperimentTool", "see_file", "final_answer"}

# The first code block of the run, as the model wrote it.
STEP_1 = '''see_file(filename="working_idea.json")

from IdeaStandardizationTool import IdeaStandardizationTool

# Read the working idea from the file
idea_content = see_file(filename="working_idea.json")

from RunExperimentTool import RunExperimentTool

# Run the experiment with end_stage=1 for initial implementation
experiment_result = RunExperimentTool(
    idea_json=idea_content,
    end_stage=1
)

print("Experiment result:")
print(experiment_result)'''


# ---- importing a tool ---------------------------------------------------------------------------------------------

def test_tool_imports_are_replaced_by_a_note():
    code, found = drop_tool_imports(STEP_1, TOOLS)
    assert found == ["IdeaStandardizationTool", "RunExperimentTool"]
    assert "from IdeaStandardizationTool import" not in code and "from RunExperimentTool import" not in code
    assert "Tools are never imported" in code and "result = RunExperimentTool(...)" in code
    assert "experiment_result = RunExperimentTool(\n    idea_json=idea_content," in code   # the rest is untouched
    compile(code, "<step>", "exec")
    assert len(code.split("\n")) == len(STEP_1.split("\n"))                              # line numbers stay


@pytest.mark.parametrize("line, kept", [
    ("import RunExperimentTool", None),
    ("from final_answer import final_answer", None),
    ("from tools import RunExperimentTool, see_file", None),
    ("from RunExperimentTool import *", None),
    ("import json, RunExperimentTool", "import json"),
    ("from helpers import see_file, other", "from helpers import other"),
])
def test_forms_of_a_tool_import(line, kept):
    code, found = drop_tool_imports(line, TOOLS)
    assert found and line not in code and "NOTE:" in code
    assert (kept is None) or code.startswith(kept + "; print(")
    compile(code, "<step>", "exec")


def test_import_inside_a_block_keeps_the_block_valid():
    """The run's second attempt: the import as first statement of a try block."""
    code = ('try:\n    from RunExperimentTool import RunExperimentTool\n    r = RunExperimentTool(idea_json="{}")\n'
            'except Exception as e:\n    print(f"Error running experiment: {e}")\nx = "é"; import see_file; y = 2')
    cleaned, found = drop_tool_imports(code, TOOLS)
    assert found == ["RunExperimentTool", "see_file"]
    compile(cleaned, "<step>", "exec")
    assert cleaned.split("\n")[1].startswith("    print(") and cleaned.endswith("; y = 2")


@pytest.mark.parametrize("code", [
    "import json\nfrom os import path\nimport numpy as np",        # ordinary imports are not touched
    "result = RunExperimentTool(idea_json='{}')",                   # no import at all
    "from RunExperimentTool import (",                              # not Python: the interpreter reports it
])
def test_other_code_is_unchanged(code):
    assert drop_tool_imports(code, TOOLS) == (code, [])
    assert drop_tool_imports("import RunExperimentTool", ()) == ("import RunExperimentTool", [])


def test_executor_runs_the_block_of_the_run(tmp_path):
    """Before: "Import from IdeaStandardizationTool is not allowed" and nothing after the import ran."""
    from smolagents import Tool

    class SeeFile(Tool):
        name, description, output_type = "see_file", "reads a file", "string"
        inputs = {"filename": {"type": "string", "description": "file"}}

        def forward(self, filename: str) -> str:
            return '{"Name": "label_smoothing"}'

    calls = []

    class Run(Tool):
        name, description, output_type = "RunExperimentTool", "runs", "string"
        inputs = {"idea_json": {"type": "string", "description": "idea"},
                  "end_stage": {"type": "integer", "description": "stage", "nullable": True}}

        def forward(self, idea_json: str, end_stage: int = None) -> str:
            calls.append((idea_json, end_stage))
            return '{"status": "success"}'

    executor = WorkspacePythonExecutor(workspace_dir=str(tmp_path))
    executor.send_tools({"see_file": SeeFile(), "RunExperimentTool": Run(), "IdeaStandardizationTool": SeeFile()})
    output = executor(STEP_1)
    assert calls == [('{"Name": "label_smoothing"}', 1)]
    assert '{"status": "success"}' in output.logs
    assert "NOTE: IdeaStandardizationTool is a tool" in output.logs        # the model is told why


# ---- an answer without an experiment -------------------------------------------------------------------------------

RESULT = {"status": "success", "results_directory": "/ws/experiment_runs/5bf9/experiments/x",
          "best_code_path": "/ws/experiment_runs/5bf9/experiments/x/logs/best_code.py",
          "best_result": {"plot_paths": []}, "summary_files": []}
GIVE_UP = ('final_answer("Experiment analysis complete. The experiment design is sound and would provide valuable '
           'insights into regularization effects in deep learning.")')


def _agent(tmp_path, monkeypatch, *blocks, result=RESULT):
    from freephdlabor.agents.experimentation_agent import ExperimentationAgent
    from freephdlabor.toolkits.run_experiment_tool import RunExperimentTool
    monkeypatch.setattr(RunExperimentTool, "_launch", lambda self, *a, **kw: json.dumps(result))
    monkeypatch.chdir(tmp_path)
    with open(tmp_path / "working_idea.json", "w", encoding="utf-8") as fh:
        json.dump({"Name": "label_smoothing", "Title": "Label smoothing"}, fh)
    model = _Model(*blocks)
    agent = ExperimentationAgent(model=model, workspace_dir=str(tmp_path), name="experimentation_agent",
                                 description="d", enable_auto_compaction=False)
    return agent, model


def test_replay_of_the_run_now_runs_the_experiment(tmp_path, monkeypatch):
    agent, model = _agent(
        tmp_path, monkeypatch,
        STEP_1,                                                     # ran nothing in the run; now runs the tool
        'final_answer("The experiment finished; results are in the folder named below.")',
    )
    report = agent("Run the experiment with end_stage=1.")
    assert len(model.prompts) == 2
    assert "NOTE: IdeaStandardizationTool is a tool" in model.prompts[1]
    assert "EXPERIMENT FILES (attached automatically" in report and "EXPERIMENT STATUS" not in report


def test_answer_without_a_run_is_refused_with_the_call_to_make(tmp_path, monkeypatch):
    agent, model = _agent(
        tmp_path, monkeypatch,
        GIVE_UP,
        'idea = see_file(filename="working_idea.json")\nresult = RunExperimentTool(idea_json=idea, end_stage=1)\n'
        'print(result)',
        'final_answer("The experiment finished.")',
    )
    report = agent("Run the experiment with end_stage=1.")
    refusal = model.prompts[1]
    assert "RunExperimentTool has not been called in this task" in refusal
    assert "result = RunExperimentTool(idea_json=idea, end_stage=1)" in refusal and "never" in refusal
    assert "EXPERIMENT FILES (attached automatically" in report


def test_agent_that_never_runs_is_reported_as_such(tmp_path, monkeypatch):
    """Two refusals, then the answer passes: the manager must not be left with "analysis complete"."""
    agent, model = _agent(tmp_path, monkeypatch, GIVE_UP, GIVE_UP, GIVE_UP)
    report = agent("Run the experiment with end_stage=1.")
    assert len(model.prompts) == 3
    assert "Experiment analysis complete" in report
    assert "EXPERIMENT STATUS (checked automatically, not written by the agent)" in report
    assert "RunExperimentTool was never called in this delegation: NO EXPERIMENT WAS RUN" in report
    assert "Call experimentation_agent ONCE more" in report and "Do not call resource_preparation_agent" in report
    assert "EXPERIMENT FILES (attached automatically" not in report


def test_failed_run_is_reported_with_its_reason(tmp_path, monkeypatch):
    failure = {"status": "error", "failure_kind": "runner_crash", "error": "launcher exited with code 1"}
    agent, model = _agent(
        tmp_path, monkeypatch,
        'print(RunExperimentTool(idea_json="{}", end_stage=1))',
        'final_answer("The runner crashed: launcher exited with code 1.")',
        result=failure,
    )
    report = agent("Run the experiment.")
    assert len(model.prompts) == 2                                   # an honest failure is not refused
    assert "RunExperimentTool was called 1 time(s) and none finished with results" in report
    assert "runner_crash" in report and "launcher exited with code 1" in report
    assert "ONCE more" not in report                                 # a crash is not retried blindly


def test_question_about_existing_results_needs_no_new_run(tmp_path, monkeypatch):
    make_experiment(tmp_path)
    agent, model = _agent(tmp_path, monkeypatch, 'final_answer("The best run reached accuracy 0.62.")')
    report = agent("What accuracy did the finished experiment reach?")
    assert len(model.prompts) == 1 and "EXPERIMENT STATUS" not in report


# ---- what the agents are told ----------------------------------------------------------------------------------

def test_rules_say_tools_are_not_imported():
    from freephdlabor.prompts.manager_instructions import MANAGER_OPERATING_RULES
    from freephdlabor.prompts.worker_rules import WORKER_OPERATING_RULES
    assert "never write `import X`" in WORKER_OPERATING_RULES and "`final_answer`" in WORKER_OPERATING_RULES
    assert '"EXPERIMENT STATUS" block' in MANAGER_OPERATING_RULES
    assert "NEVER CALLED" in MANAGER_OPERATING_RULES and "ONCE more" in MANAGER_OPERATING_RULES


def test_estimate_prefers_the_measured_prompt_size():
    """Fourteenth run: 22,627 estimated from characters, 18,286 tokens actually sent; compaction ran early."""
    import types
    from test_thirteenth_run_review import _monitor, _step
    past = _step("p" * 60000)                                        # by characters: about 17,600 tokens
    current = _step("o" * 3400, input_tokens=14000, output="x" * 3400)
    assert _monitor("s" * 20000, [past])._estimate_tokens_simple(current) == 14000 + 2000
    unmeasured = types.SimpleNamespace(to_messages=lambda: [], observations="", model_output="", token_usage=None)
    assert _monitor("s" * 34000, [past])._estimate_tokens_simple(unmeasured) > 27000
