"""Regressions from the seventh V100 run (2026-12-16): the experiment runner spent 1.5 h re-drafting scripts that all
died on `import torchvision` because the prompt claimed every package was installed, the tree search treated a
missing module as a code bug, and no agent had a sanctioned way to install anything."""

import json
import os
import sys
import types

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RUNNER = os.path.join(ROOT, "external_tools", "run_experiment_tool")
if RUNNER not in sys.path:
    sys.path.insert(0, RUNNER)

import freephdlabor.utils  # noqa: E402,F401  (package import order)
from freephdlabor.toolkits import experiment_env as env  # noqa: E402


# ---- 1. truthful environment manifest ------------------------------------------------------------------------------

def test_installed_packages_split_and_prompt_names_missing(monkeypatch):
    present = {"torch", "numpy", "matplotlib", "datasets"}
    monkeypatch.setattr(env, "is_installed", lambda name: name in present)
    available, missing = env.installed_packages()
    assert set(available) == present and "torchvision" in missing and "timm" in missing
    prompt = env.environment_prompt()
    assert "`torch`" in prompt["Installed Packages"] and "already installed" not in prompt["Installed Packages"]
    assert "`torchvision`" in prompt["NOT installed"] and "cannot install" in prompt["NOT installed"]


def _runner_source(*parts):
    with open(os.path.join(RUNNER, "ai_scientist", "treesearch", *parts), encoding="utf-8") as fh:
        return fh.read()


def test_runner_prompt_uses_the_manifest():
    # read as text: the dev venv does not carry the runner's heavy dependencies (black, omegaconf, ...)
    src = _runner_source("parallel_agent.py")
    assert "return environment_prompt()" in src and "(all packages are already installed!)" not in src
    assert "stop_on_environment_failure(self.journal.nodes)" in src


# ---- 2. preflight ---------------------------------------------------------------------------------------------------

def test_preflight_detects_packages_the_idea_names(monkeypatch):
    monkeypatch.setattr(env, "is_installed", lambda name: name != "torchvision")
    idea = "Train a ResNet-18-sized CNN on CIFAR-10 from torchvision; compare label smoothing epsilons."
    check = env.preflight(idea)
    assert check == {"ok": False, "missing_required": [], "missing_mentioned": ["torchvision"], "python": sys.executable}
    assert env.preflight("A plain MLP on Fashion-MNIST via datasets.load_dataset")["ok"]


def test_run_experiment_tool_refuses_to_launch_on_missing_package(tmp_path, monkeypatch):
    import freephdlabor.toolkits.run_experiment_tool as rt
    monkeypatch.setattr(env, "is_installed", lambda name: name != "torchvision")
    monkeypatch.setattr(rt.RunExperimentTool, "_run_streaming",
                        staticmethod(lambda *a, **k: pytest.fail("the runner must not be launched")))
    tool = rt.RunExperimentTool(workspace_dir=str(tmp_path))
    idea = [{"Name": "ls_cifar", "Title": "Label smoothing", "Short Hypothesis": "x",
             "Abstract": "Train a small CNN on CIFAR-10 using torchvision transforms.", "Experiments": ["train"]}]
    out = json.loads(tool.forward(json.dumps(idea)))
    assert out["status"] == "preflight_failed" and out["missing_packages"] == ["torchvision"]
    assert "install_package" in out["how_to_fix"] and "Nothing was run" in out["summary"]


def test_run_experiment_tool_surfaces_the_runner_environment_failure(tmp_path, monkeypatch):
    import freephdlabor.toolkits.run_experiment_tool as rt
    monkeypatch.setattr(env, "is_installed", lambda name: True)

    def fake_run(cmd, cwd=None, env=None):
        proc_env = env
        assert proc_env["FREEPHDLABOR_ENV_FAILURE_FILE"].startswith(cwd)
        globals()["env"].write_failure_file(proc_env["FREEPHDLABOR_ENV_FAILURE_FILE"], "torchvision", 4)
        return 1, ["Experiment stopped: environment failure"]

    monkeypatch.setattr(rt.RunExperimentTool, "_run_streaming", staticmethod(fake_run))
    tool = rt.RunExperimentTool(workspace_dir=str(tmp_path))
    idea = [{"Name": "ls_cifar", "Title": "t", "Short Hypothesis": "x", "Abstract": "a CNN", "Experiments": ["e"]}]
    out = json.loads(tool.forward(json.dumps(idea)))
    assert out["status"] == "environment_failure" and out["missing_package"] == "torchvision" and out["attempts"] == 4
    assert "install_package" in out["how_to_fix"]


# ---- 3. tree-search classification ---------------------------------------------------------------------------------

def _node(exc_type, term_out, buggy=True):
    return types.SimpleNamespace(exc_type=exc_type, term_out=term_out, is_buggy=buggy)


def test_missing_module_classification():
    assert env.missing_module_from("ModuleNotFoundError", "ModuleNotFoundError: No module named 'torchvision'") == "torchvision"
    assert env.missing_module_from("ModuleNotFoundError", "No module named 'sklearn.ensemble'") == "sklearn"
    assert env.missing_module_from("ValueError", "No module named 'x'") is None
    assert env.missing_module_from("ModuleNotFoundError", "") is None
    assert env.distribution_for_module("sklearn") == "scikit-learn"


def test_shared_missing_module_requires_identical_failures_and_no_success():
    from ai_scientist.treesearch.env_manifest import shared_missing_module
    tv = "ModuleNotFoundError: No module named 'torchvision'"
    assert shared_missing_module([_node("ModuleNotFoundError", tv), _node("ModuleNotFoundError", tv)]) == "torchvision"
    assert shared_missing_module([_node("ModuleNotFoundError", tv)]) is None  # one attempt is not a pattern
    assert shared_missing_module([_node("ModuleNotFoundError", tv), _node("ModuleNotFoundError", "No module named 'timm'")]) is None
    assert shared_missing_module([_node("ModuleNotFoundError", tv), _node(None, "ok", buggy=False)]) is None
    assert shared_missing_module([_node("RuntimeError", "CUDA out of memory"), _node("RuntimeError", "CUDA out of memory")]) is None


def test_step_stops_and_writes_failure_file(tmp_path, monkeypatch):
    from ai_scientist.treesearch.env_manifest import EnvironmentFailure, stop_on_environment_failure
    tv = "ModuleNotFoundError: No module named 'torchvision'"
    nodes = [_node("ModuleNotFoundError", tv), _node("ModuleNotFoundError", tv)]
    failure_file = tmp_path / "environment_failure.json"
    monkeypatch.setenv("FREEPHDLABOR_ENV_FAILURE_FILE", str(failure_file))
    with pytest.raises(EnvironmentFailure) as err:
        stop_on_environment_failure(nodes)
    assert err.value.module == "torchvision" and err.value.attempts == 2
    report = json.loads(failure_file.read_text(encoding="utf-8"))
    assert report["status"] == "environment_failure" and report["missing_package"] == "torchvision"
    nodes.append(_node(None, "fine", buggy=False))
    stop_on_environment_failure(nodes)  # a working node means no environment failure


def test_runner_entry_catches_environment_failure():
    src = _runner_source("perform_experiments_bfts_with_agentmanager.py")
    assert "except EnvironmentFailure as exc:" in src and "from .env_manifest import EnvironmentFailure" in src


# ---- 4. allow-listed install tool -----------------------------------------------------------------------------------

def test_install_tool_refuses_when_disabled_or_not_allowed(tmp_path, monkeypatch):
    from freephdlabor.toolkits.install_package_tool import InstallPackageTool
    tool = InstallPackageTool(workspace_dir=str(tmp_path), runner=lambda *a, **k: pytest.fail("no install expected"))
    monkeypatch.setenv("FREEPHDLABOR_INSTALLABLE_PACKAGES", "")
    out = json.loads(tool.forward("torchvision"))
    assert out["status"] == "refused" and "disabled" in out["reason"]
    monkeypatch.setenv("FREEPHDLABOR_INSTALLABLE_PACKAGES", "torchvision, scikit-learn")
    out = json.loads(tool.forward("requests"))
    assert out["status"] == "refused" and "not on the allow-list" in out["reason"] and "scikit-learn" in out["reason"]
    assert json.loads(tool.forward("torchvision==0.1; rm -rf /"))["status"] == "refused"
    assert json.loads(tool.forward("Scikit_Learn"))["status"] == "already_installed"  # sklearn is in the dev venv
    log = (tmp_path / "experimentation_agent" / "package_installs.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(log) == 4 and all(json.loads(line)["status"] in ("refused", "already_installed") for line in log)


def test_install_tool_runs_pinned_command_and_verifies_import(tmp_path, monkeypatch):
    import freephdlabor.toolkits.install_package_tool as ipt
    calls = []

    def fake_runner(cmd, **kw):
        calls.append(cmd)
        monkeypatch.setattr(ipt, "is_installed", lambda name: True)  # the install "worked"
        return types.SimpleNamespace(returncode=0, stdout="Successfully installed torchvision", stderr="")

    monkeypatch.setattr(ipt, "is_installed", lambda name: False)
    monkeypatch.setattr(ipt.shutil, "which", lambda name: None)
    monkeypatch.setenv("FREEPHDLABOR_INSTALLABLE_PACKAGES", "torchvision")
    monkeypatch.setenv("FREEPHDLABOR_TORCH_INDEX_URL", "https://download.pytorch.org/whl/cu126")
    tool = ipt.InstallPackageTool(workspace_dir=str(tmp_path), runner=fake_runner)
    out = json.loads(tool.forward("torchvision"))
    assert out["status"] == "installed", out
    cmd = calls[0]
    assert cmd[:4] == [sys.executable, "-m", "pip", "install"] and "torchvision" in cmd
    assert any(a.startswith("torch==") for a in cmd), "torch must be pinned so the resolver cannot swap it"
    assert cmd[-2:] == ["--index-url", "https://download.pytorch.org/whl/cu126"]
    uv_cmd = ipt.build_command("seaborn", sys.executable, "https://x", uv="/usr/bin/uv")
    assert uv_cmd == ["/usr/bin/uv", "pip", "install", "--python", sys.executable, "seaborn"]  # no CUDA index for non-torch


def test_install_tool_reports_failed_install(tmp_path, monkeypatch):
    import freephdlabor.toolkits.install_package_tool as ipt
    monkeypatch.setattr(ipt, "is_installed", lambda name: False)
    monkeypatch.setenv("FREEPHDLABOR_INSTALLABLE_PACKAGES", "timm")
    tool = ipt.InstallPackageTool(workspace_dir=str(tmp_path),
                                  runner=lambda cmd, **k: types.SimpleNamespace(returncode=1, stdout="", stderr="No matching distribution"))
    out = json.loads(tool.forward("timm"))
    assert out["status"] == "failed" and out["returncode"] == 1 and "No matching distribution" in out["output_tail"]


def test_profile_exports_allow_list_and_agent_carries_the_tool(monkeypatch):
    import inspect
    import freephdlabor.model_factory as mf
    from freephdlabor.agents import experimentation_agent as ea
    exported = mf.apply_profile_env({"executor": "local", "experiment_env": {
        "installable_packages": ["torchvision", "timm"], "torch_index_url": "https://download.pytorch.org/whl/cu126"}})
    assert exported["FREEPHDLABOR_INSTALLABLE_PACKAGES"] == "torchvision,timm"
    assert exported["FREEPHDLABOR_TORCH_INDEX_URL"] == "https://download.pytorch.org/whl/cu126"
    assert mf.apply_profile_env({"executor": "local"})["FREEPHDLABOR_INSTALLABLE_PACKAGES"] == ""  # disabled by default
    with pytest.raises(ValueError):
        mf.apply_profile_env({"executor": "local", "experiment_env": {"installable_packages": "torchvision"}})
    monkeypatch.chdir(ROOT)
    cfg = mf.load_profile("v100-ollama")
    assert "torchvision" in cfg["experiment_env"]["installable_packages"] and "cu126" in cfg["experiment_env"]["torch_index_url"]
    assert "InstallPackageTool(workspace_dir=workspace_dir)" in inspect.getsource(ea.ExperimentationAgent.__init__)
    from freephdlabor.prompts.experimentation_instructions import EXPERIMENTATION_INSTRUCTIONS
    assert "install_package" in EXPERIMENTATION_INSTRUCTIONS and "preflight_failed" in EXPERIMENTATION_INSTRUCTIONS


def test_torchvision_declared_in_experiments_extra():
    import tomllib
    with open(os.path.join(ROOT, "pyproject.toml"), "rb") as fh:
        extras = tomllib.load(fh)["project"]["optional-dependencies"]["experiments"]
    assert any(dep.split("#")[0].strip().startswith("torchvision") for dep in extras)


# ---- 5. eighth run: the shim must not import the freephdlabor package, and runner crashes must be reported -----------

def test_env_manifest_imports_in_a_fresh_interpreter_without_the_package(tmp_path):
    """Eighth V100 run: `import freephdlabor.toolkits...` inside the runner subprocess ran the package __init__,
    which imports the agent tree and is circular there. Load from a clean interpreter, outside the repo."""
    import subprocess
    code = (
        "import sys; sys.path.insert(0, %r)\n"
        "from ai_scientist.treesearch import env_manifest as m\n"
        "assert 'freephdlabor' not in sys.modules and 'smolagents' not in sys.modules, sorted(sys.modules)\n"
        "print(m.environment_prompt()['Installed Packages'][:20])\n"
    ) % RUNNER
    proc = subprocess.run([sys.executable, "-I", "-c", code], cwd=str(tmp_path), capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.startswith("The ONLY third-party")


def test_run_experiment_tool_reports_runner_crash_with_stderr_tail(tmp_path, monkeypatch):
    import textwrap
    import freephdlabor.toolkits.run_experiment_tool as rt
    monkeypatch.setattr(env, "is_installed", lambda name: True)
    fake_runner = tmp_path / "runner"
    fake_runner.mkdir()
    (fake_runner / "bfts_config.yaml").write_text(
        "agent:\n  code: {model: x}\n  feedback: {model: x}\n  vlm_feedback: {model: x}\nreport: {model: x}\n", encoding="utf-8")
    (fake_runner / "launch_scientist_bfts.py").write_text(textwrap.dedent("""
        import sys
        print("progress line on stdout")
        sys.stderr.write("Traceback (most recent call last):\\n  File \\"x.py\\", line 1, in <module>\\n")
        sys.stderr.write("ImportError: cannot import name 'GenerateIdeaTool' from partially initialized module\\n")
        sys.exit(1)
    """), encoding="utf-8")
    tool = rt.RunExperimentTool(workspace_dir=str(tmp_path / "ws"))
    tool.ai_scientist_path = str(fake_runner)
    idea = [{"Name": "x", "Title": "t", "Short Hypothesis": "h", "Abstract": "a CNN", "Experiments": ["e"]}]
    out = json.loads(tool.forward(json.dumps(idea)))
    assert out["status"] == "failure" and out["error"].startswith("ImportError: cannot import name 'GenerateIdeaTool'")
    assert "exited with code 1" in out["summary"] and "GenerateIdeaTool" in out["summary"]
    assert any("Traceback" in ln for ln in out["stderr_tail"]) and "Do not re-run" in out["recommendation"]


def test_log_summarization_builds_its_client_lazily():
    """Importing the runner must not need an API key: the report client is created on first use from the profile."""
    src = _runner_source("log_summarization.py")
    assert "client, model = create_client(model)" not in src and "gpt-4o-2024-08-06" not in src
    assert "def report_client()" in src and "client, model = report_client()" in src
    assert "RUN_EXPERIMENT_REPORT_MODEL" in src and "no proprietary model fallback" in src
