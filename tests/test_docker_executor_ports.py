"""Each Docker-backed worker executor must get its own free host port (smolagents defaults to 8888)."""

import socket
import sys
import types

import pytest

from freephdlabor.interpreters import docker_workspace_executor as dwe


def test_allocate_distinct_ephemeral_ports():
    ports = {dwe.allocate_kernel_port() for _ in range(5)}
    assert len(ports) == 5
    assert all(1024 < p < 65536 for p in ports)


def test_allocate_from_base_skips_busy_port():
    # occupy a port, then ask for a range starting there: the busy one must be skipped
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen(1)
        base = busy.getsockname()[1]
        dwe._PORTS_IN_USE.discard(base)
        got = dwe.allocate_kernel_port(base=base, span=20)
        assert base < got < base + 20


def test_allocate_from_env_base(monkeypatch):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        base = probe.getsockname()[1]
    dwe._PORTS_IN_USE.discard(base)
    monkeypatch.setenv("FREEPHDLABOR_KERNEL_PORT_BASE", str(base))
    assert dwe.allocate_kernel_port(span=10) == base


def test_executor_receives_host_and_port(monkeypatch, tmp_path):
    captured = {}

    class FakeDockerExecutor:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    fake = types.ModuleType("smolagents")
    fake.DockerExecutor = FakeDockerExecutor
    monkeypatch.setitem(sys.modules, "smolagents", fake)

    ex1 = dwe.make_docker_workspace_executor(str(tmp_path), ["numpy"], logger=None)
    ex2 = dwe.make_docker_workspace_executor(str(tmp_path), [], logger=None)
    assert captured["host"] == "127.0.0.1"
    assert isinstance(captured["port"], int) and captured["port"] != 8888
    assert ex1 is not ex2
    assert captured["container_run_kwargs"]["cap_drop"] == ["ALL"]


def test_executor_explicit_port(monkeypatch, tmp_path):
    captured = {}

    class FakeDockerExecutor:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    fake = types.ModuleType("smolagents")
    fake.DockerExecutor = FakeDockerExecutor
    monkeypatch.setitem(sys.modules, "smolagents", fake)
    dwe.make_docker_workspace_executor(str(tmp_path), [], logger=None, port=9123)
    assert captured["port"] == 9123


def test_pip_installable_drops_stdlib_and_wildcard():
    assert dwe.pip_installable(["json", "warnings", "os.path", "*", "numpy", "numpy.linalg", "sklearn"]) == ["numpy", "sklearn"]


def test_remote_unsafe_tools_flags_required_init_args():
    from smolagents import Tool

    class NeedsDir(Tool):
        name = "needs_dir"
        description = "x"
        inputs = {"p": {"type": "string", "description": "p"}}
        output_type = "string"

        def __init__(self, working_dir):
            super().__init__()
            self.working_dir = working_dir

        def forward(self, p: str) -> str:
            return p

    class Plain(Tool):
        name = "plain"
        description = "x"
        inputs = {"p": {"type": "string", "description": "p"}}
        output_type = "string"

        def forward(self, p: str) -> str:
            return p

    problems = dwe.remote_unsafe_tools({"needs_dir": NeedsDir("/tmp"), "plain": Plain(), "agent": object()})
    assert set(problems) == {"needs_dir", "agent"}
    assert "working_dir" in problems["needs_dir"]


def test_freephdlabor_tools_are_not_remote_safe():
    """Documents why the V100 profiles default to the local executor."""
    import freephdlabor.utils  # noqa: F401
    from freephdlabor.toolkits.general_tools.file_editing.file_editing_tools import SeeFile

    problems = dwe.remote_unsafe_tools({"see_file": SeeFile(working_dir=".")})
    assert "see_file" in problems
