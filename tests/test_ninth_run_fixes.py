"""Regressions from the ninth V100 run (2026-12-17). The runner started but produced nothing in 1.5 h:
forked workers shared one HTTP connection, system-only prompts left qwen3-coder without an assistant turn, one worker
error killed the whole pool, and minutes per step went into LLM calls about nodes with no metric."""

import importlib.util
import io
import json
import os
import pickle
import queue
import sys
import types

import httpx
import openai
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNNER = os.path.join(ROOT, "external_tools", "run_experiment_tool")
for _p in (ROOT, RUNNER):
    if _p not in sys.path:
        sys.path.insert(0, _p)

if "black" not in sys.modules and importlib.util.find_spec("black") is None:  # formatting only; the dev venv does not carry it
    _black = types.ModuleType("black")
    _black.format_str = lambda code, mode=None: code
    _black.FileMode = lambda: None
    _black.parsing = types.SimpleNamespace(InvalidInput=ValueError)
    sys.modules["black"] = _black

import freephdlabor.utils  # noqa: E402,F401  (package import order)
from ai_scientist import local_models as lm  # noqa: E402
from ai_scientist.treesearch import journal as journal_mod  # noqa: E402
from ai_scientist.treesearch import parallel_agent as pa  # noqa: E402
from ai_scientist.treesearch.backend import backend_local as bl  # noqa: E402
from ai_scientist.treesearch.interpreter import RedirectQueue  # noqa: E402
from ai_scientist.treesearch.utils.metric import MetricValue, WorstMetricValue  # noqa: E402


class _Server:
    """Records requests; answers with the given contents (or raises the given exceptions) in order."""

    def __init__(self, *answers):
        self.answers, self.calls = list(answers), []
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        message = types.SimpleNamespace(content=answer, tool_calls=None)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)], usage=None)


def _bad_request(text):
    request = httpx.Request("POST", "http://127.0.0.1:11435/v1/chat/completions")
    return openai.BadRequestError(text, response=httpx.Response(400, request=request), body=None)


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setenv("RUN_EXPERIMENT_API_BASE", "http://127.0.0.1:11435/v1")
    monkeypatch.setenv("RUN_EXPERIMENT_PROVIDER", "ollama")
    monkeypatch.setenv("RUN_EXPERIMENT_THINK", "0")

    def install(*answers):
        fake = _Server(*answers)
        monkeypatch.setattr(bl, "_client", fake)
        monkeypatch.setattr(bl, "_client_pid", os.getpid())
        return fake

    return install


# ---- requests to the model server ----------------------------------------------------------------------------------

def test_system_only_prompt_is_sent_as_a_user_turn(server):
    fake = server("ok", "ok")
    bl.query("the whole prompt", None, model="qwen3-coder:30b")
    assert fake.calls[0]["messages"] == [{"role": "user", "content": "the whole prompt"}]
    bl.query("sys", "question", model="qwen3-coder:30b")
    assert [m["role"] for m in fake.calls[1]["messages"]] == ["system", "user"]


def test_client_is_rebuilt_in_a_forked_worker(monkeypatch):
    built = []
    monkeypatch.setattr(lm, "local_client", lambda **kw: built.append(kw) or object())
    monkeypatch.setattr(bl, "_client", None)
    monkeypatch.setattr(bl, "_client_pid", None)
    bl._setup_client()
    parent = bl._client
    bl._setup_client()
    assert bl._client is parent and len(built) == 1
    monkeypatch.setattr(bl.os, "getpid", lambda: -1)  # what a forked child sees: inherited client, other pid
    bl._setup_client()
    assert bl._client is not parent and len(built) == 2


def test_timeout_and_thinking_follow_the_profile(server, monkeypatch):
    monkeypatch.setenv("RUN_EXPERIMENT_TIMEOUT", "900")
    assert lm.local_client().timeout == 900
    monkeypatch.delenv("RUN_EXPERIMENT_TIMEOUT")
    assert lm.local_client().timeout == 1800

    fake = server("ok", "ok")
    bl.query("p", None, model="qwen3:32b")
    assert fake.calls[0]["reasoning_effort"] == "none" and fake.calls[0]["max_tokens"] == bl.DEFAULT_MAX_TOKENS
    monkeypatch.setenv("RUN_EXPERIMENT_PROVIDER", "vllm")
    bl.query("p", None, model="qwen3:32b")
    assert "reasoning_effort" not in fake.calls[1]


def test_server_without_reasoning_effort_is_retried_without_it(server):
    fake = server(_bad_request("invalid reasoning value: none"), "fine")
    assert bl.query("p", None, model="m")[0] == "fine"
    assert "reasoning_effort" not in fake.calls[1]
    server(_bad_request("invalid character 'P' looking for beginning of value"))
    with pytest.raises(openai.BadRequestError):
        bl.query("p", None, model="m")


def test_profile_exports_runner_timeout_think_and_gpus(monkeypatch):
    from freephdlabor.model_factory import experiment_tool_env
    import yaml
    with open(os.path.join(ROOT, "configs", "llm", "v100-ollama.yaml"), encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["endpoints"]["ollama"]["api_base"] = "http://127.0.0.1:11435"
    env = experiment_tool_env(cfg)
    assert env["RUN_EXPERIMENT_TIMEOUT"] == "1800" and env["RUN_EXPERIMENT_THINK"] == "0"
    assert env["RUN_EXPERIMENT_GPU_IDS"] == "4,5,6,7"


# ---- tree search ---------------------------------------------------------------------------------------------------

def test_stdout_replacement_behaves_like_a_stream():
    q = queue.Queue()
    out = RedirectQueue(q)
    assert out.isatty() is False and out.writable() and out.encoding == "utf-8"
    print("hello", file=out)
    assert q.get() == "hello"
    with pytest.raises(io.UnsupportedOperation):
        out.fileno()


def test_original_error_breaks_pickling_and_worker_error_does_not():
    with pytest.raises(TypeError):
        pickle.loads(pickle.dumps(_bad_request("boom")))
    assert str(pickle.loads(pickle.dumps(pa.WorkerError("BadRequestError: boom")))) == "BadRequestError: boom"


def _agent(monkeypatch, outcomes):
    """A ParallelAgent whose workers return/raise the given outcomes instead of running."""
    agent = pa.ParallelAgent.__new__(pa.ParallelAgent)
    agent.journal, agent.gpu_manager, agent.stage_name = journal_mod.Journal(), None, "1_x"
    agent.task_desc, agent.cfg, agent.evaluation_metrics, agent.timeout = "t", None, "m", 5
    agent.best_stage1_node = agent.best_stage2_node = agent.best_stage3_node = None
    agent._failed_steps = 0

    class Future:
        def __init__(self, outcome):
            self.outcome = outcome

        def result(self, timeout=None):
            if isinstance(self.outcome, Exception):
                raise self.outcome
            return self.outcome

    agent.executor = types.SimpleNamespace(submit=lambda *a, **k: Future(outcomes.pop(0)))
    monkeypatch.setattr(agent, "_select_parallel_nodes", lambda: [None, None])
    return agent


def _node(**kw):
    node = journal_mod.Node(plan="p", code="x = 1")
    node.is_buggy, node.metric, node._term_out = True, WorstMetricValue(), []
    for key, value in kw.items():
        setattr(node, key, value)
    return node


def test_one_failed_worker_keeps_the_other_result(monkeypatch):
    agent = _agent(monkeypatch, [pa.WorkerError("BadRequestError: x"), _node().to_dict()])
    agent.step(None)
    assert len(agent.journal) == 1 and agent._failed_steps == 0


def test_run_stops_when_every_worker_keeps_failing(monkeypatch):
    agent = _agent(monkeypatch, [pa.WorkerError("APIConnectionError: server down")] * 6)
    agent.step(None)
    agent.step(None)
    with pytest.raises(pa.WorkerError, match="server down"):
        agent.step(None)


def _coder(monkeypatch, *answers):
    answers = list(answers)
    monkeypatch.setattr(pa, "query", lambda **kw: answers.pop(0))
    agent = pa.MinimalAgent.__new__(pa.MinimalAgent)
    code = types.SimpleNamespace(model="m", temp=1.0)
    agent.cfg = types.SimpleNamespace(agent=types.SimpleNamespace(code=code))
    return agent


def test_code_fragments_are_never_executed(monkeypatch):
    plan, code = _coder(monkeypatch, ".org", "igo", "").plan_and_code_query({})
    assert plan == ""
    with pytest.raises(RuntimeError, match="no valid python code block"):
        exec(compile(code, "runfile.py", "exec"), {})


def test_fenced_code_without_outline_is_accepted(monkeypatch):
    plan, code = _coder(monkeypatch, "```python\nprint(1)\n```").plan_and_code_query({})
    assert code.strip() == "print(1)" and plan


def test_no_llm_call_when_no_node_has_a_result(monkeypatch):
    monkeypatch.setattr(journal_mod, "query", lambda **kw: pytest.fail("no LLM call expected"))
    journal = journal_mod.Journal()
    for text in ("missing namespace in dataset id", "no isatty"):
        journal.append(_node(analysis=text, exc_type="ValueError"))
    assert journal.get_best_node(only_good=False) is journal.nodes[-1]
    summary = journal.generate_summary()
    assert "ValueError: missing namespace in dataset id" in summary and "no isatty" in summary


def test_summary_is_generated_once_per_journal_state(monkeypatch):
    calls = []
    monkeypatch.setattr(journal_mod, "query", lambda **kw: calls.append(1) or "summary")
    journal = journal_mod.Journal()
    journal.append(_node(is_buggy=False, is_buggy_plots=False, analysis="works"))
    assert journal.generate_summary() == journal.generate_summary() == "summary" and len(calls) == 1
    journal.append(_node(analysis="broke"))
    journal.generate_summary()
    assert len(calls) == 2


def test_experiments_stay_on_the_allowed_gpus(monkeypatch):
    monkeypatch.setenv("RUN_EXPERIMENT_GPU_IDS", "4,5,6,7")
    assert pa.allowed_gpu_ids(8) == [4, 5, 6, 7]
    monkeypatch.setattr(pa, "free_gpu_memory", lambda: {0: 32000, 4: 2000, 5: 9000, 6: 20000, 7: 100})
    manager = pa.GPUManager(pa.allowed_gpu_ids(8))
    assert manager.acquire_gpu("worker_0") == 6 and manager.acquire_gpu("worker_1") == 5
    manager.release_gpu("worker_0")
    assert manager.acquire_gpu("worker_0") == 6
    with pytest.raises(ValueError):
        pa.allowed_gpu_ids(2)
    monkeypatch.setenv("RUN_EXPERIMENT_GPU_IDS", "")
    assert pa.allowed_gpu_ids(2) == [0, 1]


def test_environment_prompt_gives_full_dataset_ids(monkeypatch):
    from freephdlabor.toolkits import experiment_env as env
    monkeypatch.setattr(env, "is_installed", lambda name: True)
    assert "`uoft-cs/cifar10`" in env.environment_prompt()["HuggingFace datasets"]
    monkeypatch.setattr(env, "is_installed", lambda name: name != "datasets")
    assert "HuggingFace datasets" not in env.environment_prompt()


# ---- what the agents are told --------------------------------------------------------------------------------------

IDEA = json.dumps([{"Name": "ls", "Title": "t", "Short Hypothesis": "x", "Abstract": "a CNN", "Experiments": ["e"]}])


def _fake_runner(monkeypatch, nodes, returncode, stderr):
    import freephdlabor.toolkits.run_experiment_tool as rt
    from freephdlabor.toolkits import experiment_env as env
    monkeypatch.setattr(env, "is_installed", lambda name: True)

    def run(cmd, cwd=None, env=None):
        log = os.path.join(cwd, "experiments", "exp_0", "logs", "0-run")
        stage = os.path.join(log, "stage_1_initial")
        os.makedirs(stage)
        with open(os.path.join(stage, "journal.json"), "w", encoding="utf-8") as fh:
            json.dump({"nodes": nodes}, fh)
        with open(os.path.join(log, "research_summary.json"), "w", encoding="utf-8") as fh:
            json.dump({"best node": {"code": "print(1)"}}, fh)
        return returncode, stderr

    monkeypatch.setattr(rt.RunExperimentTool, "_run_streaming", staticmethod(run))
    return rt.RunExperimentTool


def test_only_failed_attempts_is_not_a_success(tmp_path, monkeypatch):
    tool = _fake_runner(monkeypatch, [{"is_buggy": True}] * 20, 0, [])(workspace_dir=str(tmp_path))
    out = json.loads(tool.forward(IDEA))
    assert out["status"] == "failure" and out["failure_kind"] == "no_working_experiment" and out["attempts"] == 20


def test_crash_report_counts_attempts_and_names_the_error(tmp_path, monkeypatch):
    nodes = [{"is_buggy": True}, {"is_buggy": False}]
    tool = _fake_runner(monkeypatch, nodes, 1, ["WorkerError: server down"])(workspace_dir=str(tmp_path))
    out = json.loads(tool.forward(IDEA))
    assert out["failure_kind"] == "runner_crash" and "after 2 attempts (1 working)" in out["summary"]
    assert "server down" in out["error"] and "do not propose a different one" in out["recommendation"]


def test_manager_keeps_the_users_experiment():
    from freephdlabor.prompts.manager_instructions import MANAGER_OPERATING_RULES as rules
    assert "KEEP THE USER'S EXPERIMENT" in rules and "a new idea would hit the same fault" in rules


# ---- reading papers ------------------------------------------------------------------------------------------------

@pytest.fixture
def papers(tmp_path):
    import fitz
    folder = tmp_path / "ideation_agent" / "downloaded_papers"
    folder.mkdir(parents=True)
    for name in ("a.pdf", "b.pdf"):
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), f"Abstract of paper {name}")
        doc.save(str(folder / name))
        doc.close()
    return tmp_path


def _pdf_tool(workspace):
    from freephdlabor.toolkits.writeup.vlm_document_analysis_tool import VLMDocumentAnalysisTool
    return VLMDocumentAnalysisTool(working_dir=str(workspace))


@pytest.mark.parametrize("pattern", ["downloaded_papers/*.pdf", "ideation_agent/downloaded_papers", "ABS"])
def test_several_papers_return_an_overview(papers, pattern):
    if pattern == "ABS":
        pattern = str(papers / "ideation_agent" / "downloaded_papers" / "*.pdf")
    out = json.loads(_pdf_tool(papers).forward(pattern, "pdf_reading"))
    assert out["analysis_type"] == "paper_overview"
    assert [p["first_page"] for p in out["papers"]] == ["Abstract of paper a.pdf", "Abstract of paper b.pdf"]


def test_wildcards_cannot_leave_the_workspace(papers):
    tool = _pdf_tool(papers / "ideation_agent")
    (papers / "outside.pdf").write_bytes(b"%PDF-1.4")
    assert tool._expand_glob("../*.pdf") == [] and tool._expand_glob(str(papers / "*.pdf")) == []


def test_reading_a_paper_looks_at_few_distinct_large_figures(monkeypatch, tmp_path):
    def image(i, xref, width, height, path="img.png"):
        return {"image_id": i, "xref": xref, "width": width, "height": height, "image_path": path}

    thumbnails = [image(i, i, 64, 64) for i in range(100)]
    figures = [image(100 + i, 100 + i, 400 + i, 400) for i in range(6)]
    repeated, broken = image(200, 105, 405, 400), image(201, 201, 900, 900, None)
    chosen = _pdf_tool(tmp_path)._main_figures(thumbnails + figures + [repeated, broken])
    assert [c["image_id"] for c in chosen] == [102, 103, 104, 105]
    monkeypatch.setenv("FREEPHDLABOR_VLM_MAX_FIGURES", "0")
    assert _pdf_tool(tmp_path)._main_figures(figures) == []
