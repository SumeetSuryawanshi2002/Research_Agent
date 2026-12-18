"""
The real experiment runner, started by RunExperimentTool as in production, against a scripted model server.

The eleventh V100 run trained every model and then failed in code that had never been executed before: the report
step (`NameError: client`), the summary of a run limited with end_stage, and the final-figures step. Unit tests of
single functions did not reach them. This test follows one experiment through all of it: two drafts, execution,
metric parsing, plots, plot analysis, seed runs, seed aggregation, the report, the final figures and the tool's
result. It takes about a minute and needs no GPU and no model.

On Windows the runner's results paths exceed the 260-character limit under pytest's temporary folder; set
FREEPHDLABOR_E2E_DIR to a short folder (for example C:\\Users\\<you>\\.e2e) to run it there.
"""

import glob
import importlib.util
import json
import os
import shutil
import sys
import tempfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scripted_model_server import ScriptedModelServer  # noqa: E402

import freephdlabor.utils  # noqa: E402,F401  (package import order)



def _installed(module):
    try:
        return importlib.util.find_spec(module) is not None
    except ValueError:  # another test file left a stand-in module without a spec: not installed
        return False


MISSING = [m for m in ("black", "pypdf", "torch", "matplotlib") if not _installed(m)]
SHORT_DIR = os.environ.get("FREEPHDLABOR_E2E_DIR")
pytestmark = [
    pytest.mark.skipif(bool(MISSING), reason=f"the runner needs {', '.join(MISSING)} (install the experiments extra)"),
    pytest.mark.skipif(sys.platform == "win32" and not SHORT_DIR, reason="needs a short FREEPHDLABOR_E2E_DIR on Windows"),
]

TASK = ("Does regularisation help logistic regression? Use the SYNTHETIC-BLOBS-7 dataset.\n"
        "The experimentation agent must call RunExperimentTool with end_stage=1.")
IDEA = {"Name": "s", "Title": "Regularised logistic regression", "Short Hypothesis": "It helps a little.",
        "Abstract": "A small study.", "Experiments": ["Train with and without L2."],
        "Risk Factors and Limitations": ["Synthetic data."]}


@pytest.fixture
def workspace(tmp_path):
    if not SHORT_DIR:
        yield str(tmp_path)
        return
    os.makedirs(SHORT_DIR, exist_ok=True)
    folder = tempfile.mkdtemp(prefix="t", dir=SHORT_DIR)
    try:
        yield folder
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def _run(workspace, monkeypatch, server):
    from freephdlabor.toolkits.run_experiment_tool import RunExperimentTool
    from freephdlabor.user_task import record_user_task

    for key, value in {
        "RUN_EXPERIMENT_PROVIDER": "ollama", "RUN_EXPERIMENT_API_BASE": server.url, "RUN_EXPERIMENT_API_KEY": "EMPTY",
        "RUN_EXPERIMENT_CODE_MODEL": "scripted-code", "RUN_EXPERIMENT_FEEDBACK_MODEL": "scripted-feedback",
        "RUN_EXPERIMENT_VLM_MODEL": "scripted-vlm", "RUN_EXPERIMENT_REPORT_MODEL": "scripted-report",
        "RUN_EXPERIMENT_THINK": "0", "RUN_EXPERIMENT_TIMEOUT": "60", "FREEPHDLABOR_SKIP_PREFLIGHT": "1",
        "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "DISPLAY": "localhost:11.0",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("RUN_EXPERIMENT_GPU_IDS", raising=False)
    record_user_task(workspace, TASK)
    tool = RunExperimentTool(workspace_dir=workspace)
    return tool, json.loads(tool.forward(json.dumps([IDEA]), end_stage=4))


def _experiment_dir(workspace):
    return glob.glob(os.path.join(workspace, "experiment_runs", "*", "experiments", "*"))[0]


def _journal_nodes(exp_dir):
    path = glob.glob(os.path.join(exp_dir, "logs", "0-run", "stage_*", "journal.json"))[0]
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)["nodes"]


def _load(exp_dir, name):
    with open(os.path.join(exp_dir, "logs", "0-run", name), encoding="utf-8") as fh:
        return json.load(fh)


def test_one_experiment_from_draft_to_tool_result(workspace, monkeypatch, capfd):
    with ScriptedModelServer() as server:
        tool, out = _run(workspace, monkeypatch, server)
        requests = server.requests
        before = len(requests)
        again = json.loads(tool.forward(json.dumps([IDEA])))
        assert len(server.requests) == before and "NOT launched again" in again["repeat_call"]

    console = capfd.readouterr()
    assert out["status"] == "success", (out, console.err[-3000:])
    assert "Configured to run stages 1-1" in console.out  # end_stage from the user's task, not the agent's 4

    # the result the agent reports from
    assert out["working_attempts"] >= 3 and out["stage"].startswith("1_initial_implementation")
    assert "RESULTS TABLE" in out["best_result"]["script_output"]
    assert out["best_result"]["metric"]["value"]["metric_names"][0]["metric_name"] == "validation accuracy"
    assert len(out["seed_runs"]) == 2 and all("RESULTS TABLE" in s["script_output"] for s in out["seed_runs"])
    assert out["stage_summary"]["Experiment_description"]
    with open(out["best_code_path"], encoding="utf-8") as fh:
        assert "experiment_data.npy" in fh.read()
    assert len(json.dumps(out)) < 20000
    best = out["best_result"]
    for path in best["plot_paths"] + best["exp_results_npy_files"] + [best["exp_results_dir"]]:
        assert os.path.isabs(path) and os.path.exists(path), path  # usable from any working directory

    # the files the writeup agents read
    exp_dir = _experiment_dir(workspace)
    research, ablation = _load(exp_dir, "research_summary.json"), _load(exp_dir, "ablation_summary.json")
    assert research["best node"]["plot_paths"] and "ended after stage" in research["note"]
    assert "aggregated results of nodes with different seeds" in research and ablation == []
    assert isinstance(_load(exp_dir, "baseline_summary.json"), dict)
    assert os.listdir(os.path.join(exp_dir, "figures")) == ["final_accuracy.png"]

    # the tree search: both drafts worked, two seed runs and their aggregate were added
    nodes = _journal_nodes(exp_dir)
    assert all(n["is_buggy"] is False for n in nodes)
    assert sum(bool(n["is_seed_node"]) and not n["is_seed_agg_node"] for n in nodes) == 2
    assert sum(bool(n["is_seed_agg_node"]) for n in nodes) == 1

    # every kind of request went to the model configured for it
    models = {}
    for request in requests:
        models.setdefault(request["kind"], set()).add(request["model"])
    assert models["experiment_code"] == {"scripted-code"} and models["report"] == {"scripted-report"}
    assert models["figures_code"] == {"scripted-report"} and models["tool:analyze_experiment_plots"] == {"scripted-vlm"}
    assert models["tool:submit_review"] == {"scripted-feedback"} and "aggregate_code" in models
    assert len([r for r in requests if r["kind"] == "tool:select_best_implementation"]) <= 1

    # the user's own words reached the code writer
    drafts = [json.dumps(r["body"]["messages"]) for r in requests if r["kind"] == "experiment_code"]
    assert drafts and all("SYNTHETIC-BLOBS-7" in d for d in drafts)


def test_results_survive_a_report_model_that_fails(workspace, monkeypatch, capfd):
    with ScriptedModelServer(failing_models={"scripted-report"}) as server:
        _, out = _run(workspace, monkeypatch, server)
        refused = [r for r in server.requests if r["kind"] == "refused"]

    console = capfd.readouterr()
    assert refused, "the report model was never asked"
    assert out["status"] == "success", (out, console.err[-3000:])
    assert "RESULTS TABLE" in out["best_result"]["script_output"] and out["stage_summary"] is None
    exp_dir = _experiment_dir(workspace)
    assert "best node" in _load(exp_dir, "research_summary.json")
    # no aggregator script was written, so the experiment's own plots were copied
    figures = os.listdir(os.path.join(exp_dir, "figures"))
    assert figures and all(f.endswith(".png") for f in figures)
