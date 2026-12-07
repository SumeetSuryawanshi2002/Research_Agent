"""
Docker-backed code executor for worker agents.

Wraps ``smolagents.DockerExecutor`` (a Jupyter kernel inside a container) so that agent-generated
Python runs isolated from the host, with the agent workspace bind-mounted at the same absolute
path as on the host (so file paths in observations stay valid for the other agents).

Limitations (smolagents 1.26), and why this is **experimental** for freephdlabor:
* a remote executor does not only run the agent's own Python in the container: smolagents ships
  the *source of every tool* into the kernel and runs the tools there too (``send_tools``). That
  requires every tool to pass ``validate_tool_attributes`` (no required ``__init__`` arguments, no
  module-level imports used in methods) and to be runnable without the host venv, the workspace
  path, LaTeX or Docker. freephdlabor's tools (``working_dir`` everywhere, ``RunExperimentTool``,
  LaTeX compiler, VLM client) are host-side tools, so ``BaseResearchAgent`` falls back to the local
  executor, with a warning, for any agent whose tools are not remote-safe (see
  :func:`remote_unsafe_tools`). Sandboxing of generated ML code therefore belongs at the
  ``RunExperimentTool`` subprocess, not at the agent executor;
* an agent that *manages* other agents cannot use a remote executor at all;
* the container needs the Python packages the agent's tools import. Use
  ``docker/Dockerfile.agent-kernel`` (built automatically on first use) and extend it as needed.

Enable with ``executor: docker`` in the LLM profile (exported as FREEPHDLABOR_EXECUTOR=docker).

Ports: smolagents binds the kernel gateway to a fixed host port (8888) by default, which clashes
with anything else on that port (SearXNG, Jupyter) and between the worker agents themselves, since
each builds its own executor. Here every executor gets its own free localhost port. Set
FREEPHDLABOR_KERNEL_PORT_BASE to scan upwards from a fixed base instead of asking the OS for an
ephemeral port (handy when a firewall whitelists a range).
"""

from __future__ import annotations

import os
import socket
import sys
import threading
from typing import Any, Dict, List, Optional

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_IMAGE = os.environ.get("FREEPHDLABOR_KERNEL_IMAGE", "freephdlabor-kernel")


_PORT_LOCK = threading.Lock()
_PORTS_IN_USE: set = set()


def _port_is_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True


def allocate_kernel_port(host: str = "127.0.0.1", base: Optional[int] = None, span: int = 200) -> int:
    """Pick a free TCP port on ``host`` for a kernel gateway, never handing out the same one twice.

    With ``base`` (or FREEPHDLABOR_KERNEL_PORT_BASE) set, ports ``base .. base+span`` are tried in
    order; otherwise the OS chooses an ephemeral port.
    """
    env_base = os.environ.get("FREEPHDLABOR_KERNEL_PORT_BASE")
    if base is None and env_base:
        base = int(env_base)
    with _PORT_LOCK:
        if base is not None:
            for port in range(base, base + span):
                if port not in _PORTS_IN_USE and _port_is_free(host, port):
                    _PORTS_IN_USE.add(port)
                    return port
            raise RuntimeError(f"no free kernel port in {base}-{base + span - 1} on {host}")
        for _ in range(50):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.bind((host, 0))
                port = sock.getsockname()[1]
            if port not in _PORTS_IN_USE:
                _PORTS_IN_USE.add(port)
                return port
        raise RuntimeError(f"could not allocate a free kernel port on {host}")


def remote_unsafe_tools(tools: Dict[str, Any]) -> Dict[str, str]:
    """Return ``{tool_name: reason}`` for tools smolagents could not re-create inside a remote kernel."""
    from smolagents.tool_validation import validate_tool_attributes
    from smolagents.tools import Tool

    problems: Dict[str, str] = {}
    for name, tool in tools.items():
        if not isinstance(tool, Tool):
            problems[name] = "not a Tool (managed agent)"
            continue
        try:
            validate_tool_attributes(tool.__class__)
        except Exception as exc:  # noqa: BLE001
            first = str(exc).strip().splitlines()
            problems[name] = first[1] if len(first) > 1 else (first[0] if first else "validation failed")
    return problems


def pip_installable(imports: Optional[List[str]]) -> List[str]:
    """Drop stdlib modules and wildcards: smolagents pip-installs every name it is given."""
    stdlib = getattr(sys, "stdlib_module_names", set())
    out: List[str] = []
    for name in imports or []:
        root = name.split(".")[0]
        if name == "*" or root in stdlib or root in sys.builtin_module_names:
            continue
        if root not in out:
            out.append(root)
    return out


def _dockerfile_content() -> Optional[str]:
    path = os.path.join(REPO_ROOT, "docker", "Dockerfile.agent-kernel")
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    return None


def make_docker_workspace_executor(
    workspace_dir: str,
    additional_authorized_imports: Optional[List[str]],
    logger: Any,
    image_name: str = DEFAULT_IMAGE,
    build_new_image: Optional[bool] = None,
    extra_run_kwargs: Optional[Dict[str, Any]] = None,
    host: str = "127.0.0.1",
    port: Optional[int] = None,
):
    """Return a configured ``DockerExecutor`` with the workspace mounted read-write.

    ``port`` defaults to a free port on ``host`` (see :func:`allocate_kernel_port`).
    """
    from smolagents import DockerExecutor

    if port is None:
        port = allocate_kernel_port(host)

    workspace_abs = os.path.abspath(workspace_dir)
    host_path = workspace_abs
    # Docker Desktop on Windows accepts drive paths like C:/... for binds
    if os.name == "nt":
        host_path = workspace_abs.replace("\\", "/")
    container_path = "/workspace" if os.name == "nt" else workspace_abs

    run_kwargs: Dict[str, Any] = {
        "volumes": {host_path: {"bind": container_path, "mode": "rw"}},
        "working_dir": container_path,
        # resource limits: tune in limits.yaml later (Phase 2 safety gate)
        "mem_limit": os.environ.get("FREEPHDLABOR_KERNEL_MEM", "8g"),
        "nano_cpus": int(float(os.environ.get("FREEPHDLABOR_KERNEL_CPUS", "4")) * 1e9),
        "cap_drop": ["ALL"],
    }
    if os.environ.get("FREEPHDLABOR_KERNEL_NO_NETWORK", "0") == "1":
        run_kwargs["network_mode"] = "none"
    if extra_run_kwargs:
        run_kwargs.update(extra_run_kwargs)

    if build_new_image is None:
        build_new_image = os.environ.get("FREEPHDLABOR_KERNEL_REBUILD", "0") == "1"

    executor = DockerExecutor(
        additional_imports=pip_installable(additional_authorized_imports),
        logger=logger,
        host=host,
        port=port,
        image_name=image_name,
        build_new_image=build_new_image,
        container_run_kwargs=run_kwargs,
        dockerfile_content=_dockerfile_content(),
    )
    executor.workspace_dir = workspace_abs
    executor.container_workspace = container_path
    return executor
