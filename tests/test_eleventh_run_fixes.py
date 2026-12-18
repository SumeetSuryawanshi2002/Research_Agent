"""Regressions from the eleventh V100 run (2026-12-18). Both launches trained all 8 models, and both were reported
as failures: the report step raised `NameError: client`. The same log showed plot analyses failing on image messages,
seed aggregation indexing a third seed that does not exist, an experiment process killed through an inherited X
display, a second two-hour launch after the crash, and a final answer written before that launch had started.
The whole path is covered by tests/test_runner_end_to_end.py; these are the fast checks of each part."""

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

if "black" not in sys.modules and importlib.util.find_spec("black") is None:  # formatting only
    _black = types.ModuleType("black")
    _black.format_str = lambda code, mode=None: code
    _black.FileMode = lambda: None
    _black.parsing = types.SimpleNamespace(InvalidInput=ValueError)
    sys.modules["black"] = _black

import freephdlabor.utils  # noqa: E402,F401  (package import order)
from ai_scientist.treesearch import journal as journal_mod  # noqa: E402
from ai_scientist.treesearch import log_summarization as ls  # noqa: E402
from ai_scientist.treesearch import parallel_agent as pa  # noqa: E402
from ai_scientist.treesearch.backend import backend_local as bl  # noqa: E402
from ai_scientist.treesearch.journal import Journal, Node  # noqa: E402
from ai_scientist.treesearch.utils.metric import MetricValue  # noqa: E402


def _stage(seeds=2, aggregate=True, debug_child=False):
    """A stage-1 journal like the run's: two working drafts, seed runs and an aggregate under the second draft."""
    journal = Journal()

    def add(**kw):
        node = Node(**kw)
        node.is_buggy, node.is_buggy_plots = False, False
        node.metric = MetricValue(0.6, maximize=True)
        node._term_out = ["Results Table\n", f"row for {kw.get('plan')}\n"]
        journal.append(node)
        return node

    first = add(plan="draft one", code="print(1)")
    best = add(plan="draft two", code="print(2)")
    for seed in range(seeds):
        add(plan="Seed node", code="print(2)", parent=best, is_seed_node=True)
    if aggregate:
        add(plan="Aggregate results from multiple seeds", code="#", parent=best, is_seed_node=True, is_seed_agg_node=True)
    if debug_child:
        add(plan="fix of draft one", code="print(3)", parent=first)
    return journal, first, best


@pytest.fixture
def report_llm(monkeypatch):
    """Replaces the report model; `answers` are returned in order, an Exception is raised."""
    calls = []

    def install(*answers):
        answers = list(answers)

        def respond(prompt, client, model, system_message=None, **kw):
            calls.append({"prompt": prompt, "client": client, "model": model})
            answer = answers.pop(0) if answers else "```json\n{\"overall_plan\": \"merged\"}\n```"
            if isinstance(answer, Exception):
                raise answer
            return answer, []

        monkeypatch.setattr(ls, "get_response_from_llm", respond)
        monkeypatch.setattr(ls, "report_client", lambda: ("the-client", "the-model"))
        return calls

    return install


# ---- the report step -----------------------------------------------------------------------------------------------

def test_plan_history_uses_the_report_client(report_llm):
    calls = report_llm()
    journal, first, best = _stage(debug_child=True)
    ls.annotate_history(journal)  # raised NameError: name 'client' is not defined
    assert [(c["client"], c["model"]) for c in calls] == [("the-client", "the-model")]
    assert journal.nodes[-1].overall_plan == "merged" and first.overall_plan == "draft one"
    # seed runs repeat their parent's script: no model call for them
    assert all(n.overall_plan == "draft two" for n in journal.nodes if n.is_seed_node)


def test_plan_history_never_fails_the_report(report_llm):
    report_llm(RuntimeError("server down"), RuntimeError("server down"), RuntimeError("server down"))
    journal, _, _ = _stage(debug_child=True)
    ls.annotate_history(journal)
    assert journal.nodes[-1].overall_plan == "fix of draft one"


def test_stage_record_stands_on_the_node_the_seeds_ran_from(monkeypatch):
    journal, first, best = _stage()
    monkeypatch.setattr(Journal, "get_best_node", lambda self, **kw: pytest.fail("no model call is needed"))
    record = ls.stage_record("1_initial", journal)
    assert record["best node"]["code"] == "print(2)" and record["working_attempts"] == 5
    assert len(record["best node with different seeds"]) == 2
    assert "aggregated results of nodes with different seeds" in record
    assert record["best node"]["output_tail"].startswith("Results Table")


def test_stage_record_without_working_attempts():
    journal = Journal()
    node = Node(plan="p", code="c")
    node.is_buggy = True
    journal.append(node)
    assert ls.stage_record("1_initial", journal) == {
        "stage": "1_initial", "attempts": 1, "working_attempts": 0, "note": "No working attempt in this stage."}


def test_first_stage_summary_keeps_results_when_the_model_fails(report_llm):
    report_llm(RuntimeError("timeout"))
    journal, _, _ = _stage()
    draft, baseline, research, ablation = ls.overall_summarize([("1_initial", journal)])
    assert draft["best node"]["code"] == "print(2)" and (baseline, research, ablation) == (None, None, None)


def test_first_stage_summary_adds_the_models_prose(report_llm):
    report_llm('```json\n{"Experiment_description": "smoothing"}\n```')
    journal, _, _ = _stage()
    draft = ls.overall_summarize([("1_initial", journal)])[0]
    assert draft["Experiment_description"] == "smoothing" and draft["stage"] == "1_initial"


def test_a_run_limited_to_stage_one_still_has_a_research_summary(report_llm, tmp_path):
    report_llm(RuntimeError("timeout"))
    journal, _, _ = _stage()
    paths = ls.write_summaries({"1_initial": journal}.items(), tmp_path)
    loaded = {os.path.basename(p): json.load(open(p)) for p in paths}
    assert loaded["research_summary.json"]["best node"]["code"] == "print(2)"
    assert "ended after stage 1_initial" in loaded["research_summary.json"]["note"]
    assert loaded["ablation_summary.json"] == [] and "not run" in loaded["baseline_summary.json"]["note"]


def test_summaries_are_written_even_if_the_report_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(ls, "overall_summarize", lambda journals: 1 / 0)
    journal, _, _ = _stage()
    paths = ls.write_summaries([("1_initial", journal)], tmp_path)
    assert json.load(open(paths[2]))["best node"]["code"] == "print(2)"


def test_summaries_of_all_four_stages_are_left_as_they_are():
    full = [{"a": 1}, {"b": 2}, {"c": 3}, [{"ablation_name": "x"}]]
    assert ls.complete_summaries(full, [(str(i), None) for i in range(4)]) == full
    assert ls.complete_summaries([None] * 4, []) == [None] * 4


def test_report_retries_are_bounded():
    import inspect

    from ai_scientist import llm
    source = inspect.getsource(llm)
    assert source.count("backoff.on_exception") == source.count("max_tries=3") >= 2


# ---- final figures -------------------------------------------------------------------------------------------------

def test_summaries_of_stages_that_did_not_run_do_not_break_the_figures_step():
    from ai_scientist.perform_icbinb_writeup import filter_experiment_summaries
    summaries = {"BASELINE_SUMMARY": None, "RESEARCH_SUMMARY": {"best node": {"plot_code": "p", "code": "c"}},
                 "ABLATION_SUMMARY": {"note": "not run"}}
    assert filter_experiment_summaries(summaries, "plot_aggregation") == {
        "BASELINE_SUMMARY": {}, "RESEARCH_SUMMARY": {"best node": {"plot_code": "p"}}, "ABLATION_SUMMARY": {}}
    summaries["ABLATION_SUMMARY"] = [{"ablation_name": "a", "plot_code": "q"}, "stray", {"no_name": 1}]
    assert filter_experiment_summaries(summaries, "plot_aggregation")["ABLATION_SUMMARY"] == {"a": {"plot_code": "q"}}


def test_figures_folder_falls_back_to_the_experiments_own_plots(tmp_path):
    from ai_scientist.perform_plotting import ensure_figures
    plot = tmp_path / "acc.png"
    plot.write_bytes(b"png")
    logs = tmp_path / "logs" / "0-run"
    logs.mkdir(parents=True)
    (logs / "research_summary.json").write_text(json.dumps(
        {"best node": {"plot_paths": [str(plot), str(tmp_path / "missing.png")]}}), encoding="utf-8")
    assert ensure_figures(str(tmp_path)) == 1 and os.listdir(tmp_path / "figures") == ["acc.png"]
    plot.unlink()
    assert ensure_figures(str(tmp_path)) == 1  # figures already there: nothing to copy

    empty = tmp_path / "empty"
    empty.mkdir()
    assert ensure_figures(str(empty)) == 0 and os.path.isdir(empty / "figures")


def test_figures_step_uses_the_report_model_and_cannot_fail_the_run():
    with open(os.path.join(RUNNER, "launch_scientist_bfts.py"), encoding="utf-8") as fh:
        launcher = fh.read()
    step = launcher[launcher.index("    try:\n        aggregate_plots("):launcher.index("    ensure_figures(idea_dir)")]
    assert "except Exception" in step
    with open(os.path.join(ROOT, "freephdlabor", "toolkits", "run_experiment_tool.py"), encoding="utf-8") as fh:
        assert '"--model_agg_plots", report_model' in fh.read()


# ---- model requests ------------------------------------------------------------------------------------------------

class _Completions:
    def __init__(self, *answers):
        self.answers, self.calls = list(answers), []
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        message = types.SimpleNamespace(content=self.answers.pop(0), tool_calls=None)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)], usage=None)


def test_json_fallback_accepts_a_message_with_images(monkeypatch):
    """The plot analysis sends a list of parts; `list + str` raised and the node lost its plots."""
    monkeypatch.setenv("RUN_EXPERIMENT_API_BASE", "http://127.0.0.1:11435/v1")
    monkeypatch.setenv("RUN_EXPERIMENT_PROVIDER", "ollama")
    fake = _Completions("no tool call, no json", json.dumps(
        {"plot_analyses": [{"analysis": "a"}], "valid_plots_received": True, "vlm_feedback_summary": "s"}))
    monkeypatch.setattr(bl, "_client", fake)
    monkeypatch.setattr(bl, "_client_pid", os.getpid())
    parts = [{"type": "text", "text": "analyse"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}]
    output = bl.query(None, parts, func_spec=pa.vlm_feedback_spec, model="qwen3-vl:4b")[0]
    assert output["valid_plots_received"] is True
    sent = fake.calls[1]["messages"][-1]["content"]
    assert sent[:2] == parts and sent[2]["type"] == "text" and "analyze_experiment_plots" in sent[2]["text"]
    assert len(parts) == 2  # the caller's message is not changed


def test_best_node_is_chosen_once_per_set_of_candidates(monkeypatch):
    journal, first, best = _stage(seeds=0, aggregate=False)
    asked = []

    def choose(**kw):
        asked.append(kw["system_message"]["Candidates"])
        return {"selected_id": first.id, "reasoning": "r"}

    monkeypatch.setattr(journal_mod, "query", choose)
    assert journal.get_best_node() is first and journal.get_best_node() is first and len(asked) == 1
    # seed runs are never candidates, so adding them must not ask again
    for _ in range(2):
        seed = Node(plan="Seed node", code="c", parent=first, is_seed_node=True)
        seed.is_buggy, seed.is_buggy_plots, seed.metric = False, False, MetricValue(0.5, maximize=True)
        journal.append(seed)
    assert journal.get_best_node() is first and len(asked) == 1
    # a new candidate is a new question
    other = Node(plan="draft three", code="c")
    other.is_buggy, other.is_buggy_plots, other.metric = False, False, MetricValue(0.9, maximize=True)
    journal.append(other)
    journal.get_best_node()
    assert len(asked) == 2


def test_single_candidate_needs_no_model(monkeypatch):
    journal, first, best = _stage()
    first.is_buggy_plots = None  # plot analysis failed: not a good node
    monkeypatch.setattr(journal_mod, "query", lambda **kw: pytest.fail("one candidate: nothing to choose"))
    assert journal.get_best_node() is best


# ---- seed runs and the experiment process --------------------------------------------------------------------------

@pytest.mark.parametrize("seeds", [1, 2, 3])
def test_seed_aggregation_works_for_any_number_of_seeds(tmp_path, seeds):
    nodes = []
    for i in range(seeds):
        folder = tmp_path / f"seed{i}"
        folder.mkdir()
        (folder / "experiment_results.npy").write_bytes(b"x")
        nodes.append(types.SimpleNamespace(plot_code=f"plot {i}", exp_results_dir=str(folder)))
    prompts = []
    agent = types.SimpleNamespace(plan_and_code_query=lambda prompt: prompts.append(prompt) or ("plan", "code"))
    assert pa.ParallelAgent._aggregate_seed_eval_results(agent, nodes, None) == "code"  # IndexError with 2 seeds
    instructions = prompts[0]["Instructions"]
    assert instructions["Plotting code reference"].count("plotting code") == seeds
    paths = instructions["Experiment Data Path"].split()
    assert len(paths) == seeds and all(p.endswith("experiment_results.npy") for p in paths)


def test_seed_data_path_defaults_to_the_conventional_name():
    assert pa.seed_data_paths(types.SimpleNamespace(exp_results_dir="/gone")) == ["/gone/experiment_data.npy"]


def test_experiment_process_plots_without_a_display(tmp_path, monkeypatch):
    """`ssh -X` left DISPLAY set; matplotlib then held an X connection that killed the process with the session."""
    from ai_scientist.treesearch.interpreter import Interpreter
    monkeypatch.setenv("DISPLAY", "localhost:11.0")
    monkeypatch.delenv("MPLBACKEND", raising=False)
    interpreter = Interpreter(working_dir=tmp_path, timeout=60)
    try:
        result = interpreter.run("import os\nprint(os.environ.get('DISPLAY'), os.environ.get('MPLBACKEND'))", True)
    finally:
        interpreter.cleanup_session()
    assert "None Agg" in "".join(result.term_out)


# ---- RunExperimentTool ---------------------------------------------------------------------------------------------

IDEA = json.dumps([{"Name": "ls", "Title": "t", "Short Hypothesis": "x", "Abstract": "a CNN", "Experiments": ["e"]}])
BEST = {"code": "print('best')", "plot_code": "p" * 5000, "metric": {"value": 0.67}, "analysis": "ran",
        "plot_paths": ["a.png"], "plot_analyses": [{"analysis": "rises", "plot_path": "a.png"}],
        "output_tail": "Epsilon | Seed | Accuracy\n0.0 | 0 | 67.22"}


def _runner(monkeypatch, summaries, nodes=({"is_buggy": False},), returncode=0, stderr=()):
    import freephdlabor.toolkits.run_experiment_tool as rt
    from freephdlabor.toolkits import experiment_env as env
    monkeypatch.setattr(env, "is_installed", lambda name: True)
    launches = []

    def run(cmd, cwd=None, env=None):
        launches.append({"cmd": cmd, "env": env})
        log = os.path.join(cwd, "experiments", "exp_0", "logs", "0-run")
        os.makedirs(os.path.join(log, "stage_1_initial"))
        with open(os.path.join(log, "stage_1_initial", "journal.json"), "w", encoding="utf-8") as fh:
            json.dump({"nodes": list(nodes)}, fh)
        for name, content in summaries.items():
            with open(os.path.join(log, name), "w", encoding="utf-8") as fh:
                json.dump(content, fh)
        return returncode, list(stderr)

    monkeypatch.setattr(rt.RunExperimentTool, "_run_streaming", staticmethod(run))
    return rt.RunExperimentTool, launches


def test_success_result_is_compact_and_carries_the_numbers(tmp_path, monkeypatch):
    record = {"stage": "1_initial", "best node": BEST, "Experiment_description": "smoothing",
              "best node with different seeds": [dict(BEST, output_tail="seed table")]}
    tool_cls, launches = _runner(monkeypatch, {"research_summary.json": record})
    out = json.loads(tool_cls(workspace_dir=str(tmp_path)).forward(IDEA))
    assert out["status"] == "success" and out["stage"] == "1_initial"
    assert out["best_result"]["script_output"].endswith("67.22") and out["best_result"]["plot_analyses"] == ["rises"]
    assert out["seed_runs"] == [{"metric": {"value": 0.67}, "script_output": "seed table"}]
    assert out["stage_summary"] == {"Experiment_description": "smoothing"}
    assert "pppp" not in json.dumps(out) and open(out["best_code_path"]).read() == "print('best')"
    env, cmd = launches[0]["env"], launches[0]["cmd"]
    assert env["MPLBACKEND"] == "Agg" and "DISPLAY" not in env
    assert cmd[cmd.index("--model_agg_plots") + 1] == os.environ.get("RUN_EXPERIMENT_REPORT_MODEL", "gpt-5.6")


def test_null_research_summary_falls_back_to_the_first_stage(tmp_path, monkeypatch):
    """What a run limited with end_stage=1 wrote before the runner filled the file."""
    summaries = {"research_summary.json": None, "draft_summary.json": {"stage": "1_initial", "best node": BEST}}
    tool_cls, _ = _runner(monkeypatch, summaries)
    out = json.loads(tool_cls(workspace_dir=str(tmp_path)).forward(IDEA))
    assert out["status"] == "success" and out["best_result"]["metric"] == {"value": 0.67}


def test_missing_best_node_is_reported_without_a_python_error(tmp_path, monkeypatch):
    tool_cls, _ = _runner(monkeypatch, {"research_summary.json": None})
    out = json.loads(tool_cls(workspace_dir=str(tmp_path)).forward(IDEA))
    assert out["failure_kind"] == "no_summary" and out["working_attempts"] == 1 and "Do not re-run" in out["recommendation"]


def test_crash_after_working_attempts_says_that_results_exist(tmp_path, monkeypatch):
    tool_cls, _ = _runner(monkeypatch, {}, nodes=[{"is_buggy": False}] * 3, returncode=1, stderr=["NameError: x"])
    out = json.loads(tool_cls(workspace_dir=str(tmp_path)).forward(IDEA))
    assert out["failure_kind"] == "runner_crash" and out["working_attempts"] == 3
    assert "3 attempt(s) finished before the crash" in out["recommendation"]


@pytest.mark.parametrize("returncode, repeated", [(1, True), (0, True)])
def test_a_finished_launch_is_never_repeated(tmp_path, monkeypatch, returncode, repeated):
    """The agent re-ran with end_stage=2 after the crash: two more hours for the same result."""
    summaries = {"research_summary.json": {"stage": "1_initial", "best node": BEST}}
    tool_cls, launches = _runner(monkeypatch, summaries, returncode=returncode, stderr=["NameError: x"])
    tool = tool_cls(workspace_dir=str(tmp_path))
    first = json.loads(tool.forward(IDEA))
    second = json.loads(tool.forward(json.dumps(json.loads(IDEA)[0]), end_stage=2))  # same idea, other form
    assert len(launches) == 1 and "NOT launched again" in second["repeat_call"]
    assert second["status"] == first["status"] and "repeat_call" not in first
    other = json.loads(IDEA)
    other[0]["Title"] = "another idea"
    tool.forward(json.dumps(other))
    assert len(launches) == 2


def test_a_launch_stopped_by_a_missing_package_can_be_repeated(tmp_path, monkeypatch):
    import freephdlabor.toolkits.run_experiment_tool as rt
    from freephdlabor.toolkits import experiment_env as env
    checks = []
    monkeypatch.setattr(env, "preflight", lambda idea: checks.append(idea) or {
        "ok": False, "missing_required": ["torchvision"], "missing_mentioned": [], "python": "py"})
    tool = rt.RunExperimentTool(workspace_dir=str(tmp_path))
    assert json.loads(tool.forward(IDEA))["status"] == "preflight_failed"
    assert json.loads(tool.forward(IDEA))["status"] == "preflight_failed" and len(checks) == 2


# ---- the experimentation agent -------------------------------------------------------------------------------------

class _Model:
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


def test_answer_written_before_the_result_is_rejected(tmp_path, monkeypatch):
    from freephdlabor.agents.experimentation_agent import ExperimentationAgent
    from freephdlabor.toolkits.run_experiment_tool import RunExperimentTool
    launches = []
    monkeypatch.setattr(RunExperimentTool, "_launch", lambda self, *a, **kw: launches.append(a) or json.dumps(
        {"status": "success", "best_result": {"script_output": "accuracy 67.22"}}))
    model = _Model(
        'r = RunExperimentTool(idea_json="{}")\nprint(r)\nfinal_answer("The experiment failed.")',
        'r = RunExperimentTool(idea_json="{}")\nprint(r)',
        'final_answer("accuracy 67.22")',
    )
    agent = ExperimentationAgent(model=model, workspace_dir=str(tmp_path), name="experimentation_agent",
                                 description="d", enable_auto_compaction=False)
    assert agent.run("run it") == "accuracy 67.22"
    assert len(launches) == 1  # the second call was answered from memory
    second_prompt = model.prompts[1]
    assert "written before the" in second_prompt and "NOT accepted" in second_prompt
    assert "accuracy 67.22" in second_prompt  # the result it had not read is in front of it
    assert "NOT launched again" in model.prompts[2]


def test_instructions_forbid_a_second_launch_and_a_blind_answer():
    from freephdlabor.prompts.experimentation_instructions import EXPERIMENTATION_INSTRUCTIONS as text
    assert "NEVER put `final_answer` in the same" in text and "do NOT call RunExperimentTool again" in text
    from freephdlabor.toolkits import experiment_env as env
    prompt = env.environment_prompt()
    if "HuggingFace image datasets" in prompt:
        assert "with_format('torch')" in prompt["HuggingFace image datasets"]


def test_no_undefined_names_in_the_runner():
    """`client` was a leftover of a refactor; nothing ran that line until a run got as far as the report."""
    pyflakes = pytest.importorskip("pyflakes.api")
    from pyflakes import reporter as rep
    import io
    out = io.StringIO()
    tree = os.path.join(RUNNER, "ai_scientist", "treesearch")
    files = [os.path.join(tree, f) for f in ("log_summarization.py", "parallel_agent.py", "journal.py", "interpreter.py",
                                             os.path.join("backend", "backend_local.py"))]
    files += [os.path.join(RUNNER, "ai_scientist", "perform_plotting.py"), os.path.join(RUNNER, "ai_scientist", "llm.py"),
              os.path.join(RUNNER, "ai_scientist", "local_models.py"),
              os.path.join(ROOT, "freephdlabor", "toolkits", "run_experiment_tool.py")]
    for path in files:
        pyflakes.checkPath(path, rep.Reporter(out, out))
    undefined = [line for line in out.getvalue().splitlines() if "undefined name" in line]
    assert undefined == []


# ---- figures drawn from numbers that no experiment produced --------------------------------------------------------

# Lines of the script a real local model (qwen3:4b-instruct) wrote for a run that had recorded one accuracy curve.
INVENTED = '''
import numpy as np
import matplotlib.pyplot as plt
data = np.load("experiment_results/experiment_ab/experiment_data.npy", allow_pickle=True).item()
plt.plot(data["synthetic"]["metrics"]["val"])
plt.savefig("figures/synthetic_validation_accuracy.png")
accuracy_values = [0.65, 0.72, 0.78, 0.55]  # realistic values based on logistic regression behavior
train_acc = np.linspace(0.4, 0.9, 100)  # smooth increasing curve
y_scores = np.random.beta(2, 2, 500)
'''

HONEST = '''
import numpy as np
import matplotlib.pyplot as plt
np.random.seed(0)
data = np.load("experiment_results/experiment_ab/experiment_data.npy", allow_pickle=True).item()
epochs = np.arange(len(data["cifar10"]["losses"]["train"]))
bins = np.linspace(0.0, 1.0, 11)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), gridspec_kw={"width_ratios": [1.5, 1, 1]})
axes[0].plot(epochs, data["cifar10"]["losses"]["train"])
axes[1].plot([0, 1], [0, 1], linestyle="--")
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig("figures/loss.png", dpi=300)
'''


def test_scripts_with_invented_numbers_are_recognised():
    from ai_scientist.perform_plotting import invented_data
    reasons = "\n".join(invented_data(INVENTED))
    assert "line 7: result numbers are written into the script" in reasons
    assert "line 8: a curve is generated with `np.linspace`" in reasons
    assert "line 9: `np.random.beta(...)` generates random data" in reasons
    assert invented_data(HONEST) == []
    assert invented_data("import matplotlib.pyplot as plt\nplt.plot(range(3))") == ["the script reads no result file"]
    assert invented_data("def broken(:") == []  # fails when run; the error goes back to the model


def _aggregate(tmp_path, monkeypatch, *answers):
    """aggregate_plots + ensure_figures on a finished run whose best attempt saved one plot."""
    from ai_scientist import perform_plotting as pp
    own_plot = tmp_path / "experiment_results" / "experiment_ab" / "accuracy.png"
    own_plot.parent.mkdir(parents=True)
    own_plot.write_bytes(b"png")
    logs = tmp_path / "logs" / "0-run"
    logs.mkdir(parents=True)
    best = {"plot_code": "plt.plot(data)  # the attempt's own plotting code", "plot_paths": [str(own_plot)]}
    (logs / "research_summary.json").write_text(json.dumps({"best node": best}), encoding="utf-8")
    (tmp_path / "idea.md").write_text("an idea", encoding="utf-8")
    answers, prompts = list(answers), []

    def respond(prompt, client, model, system_message=None, msg_history=None, **kw):
        prompts.append(prompt)
        return answers.pop(0), []

    monkeypatch.setattr(pp, "create_client", lambda model: ("client", model))
    monkeypatch.setattr(pp, "get_response_from_llm", respond)
    pp.aggregate_plots(base_folder=str(tmp_path), model="m", n_reflections=1)
    pp.ensure_figures(str(tmp_path))
    return prompts, sorted(os.listdir(tmp_path / "figures")), (tmp_path / "auto_plot_aggregator.py").read_text()


def test_a_script_with_invented_numbers_is_not_run(tmp_path, monkeypatch):
    invented = INVENTED.replace('plt.savefig("figures/', 'import os; os.makedirs("figures", exist_ok=True); plt.savefig("figures/')
    prompts, figures, script = _aggregate(tmp_path, monkeypatch, f"```python\n{invented}```", "I am done")
    assert "SCRIPT REJECTED, NOT RUN" in prompts[1] and "line 7" in prompts[1]  # the model is told why
    assert figures == ["accuracy.png"]  # only the plot the experiment itself made
    assert "the attempt's own plotting code" in script and "realistic values" not in script
    from ai_scientist.perform_plotting import AGGREGATOR_SYSTEM_MSG
    assert "Never write result numbers into the script" in AGGREGATOR_SYSTEM_MSG


def test_a_script_that_reads_the_results_is_run(tmp_path, monkeypatch):
    honest = (
        "import os\nfigures = os.listdir('experiment_results/experiment_ab')\n"
        "os.makedirs('figures', exist_ok=True)\nopen('figures/final.png', 'wb').write(b'png')\n"
    )
    prompts, figures, script = _aggregate(tmp_path, monkeypatch, f"```python\n{honest}```", "I am done")
    assert figures == ["final.png"] and script.strip() == honest.strip()
    assert "produced 1 figure(s)" in prompts[1]
