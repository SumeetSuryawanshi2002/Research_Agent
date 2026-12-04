"""
Docker-backed code executor for worker agents.

Wraps ``smolagents.DockerExecutor`` (a Jupyter kernel inside a container) so that agent-generated
Python runs isolated from the host, with the agent workspace bind-mounted at the same absolute
path as on the host (so file paths in observations stay valid for the other agents).

Limitations (smolagents 1.26):
* an agent that *manages* other agents cannot use a remote executor; ``BaseResearchAgent``
  therefore only switches workers to Docker and keeps the manager on the local executor;
* the container needs the Python packages the agent's tools import. Use
  ``docker/Dockerfile.agent-kernel`` (built automatically on first use) and extend it as needed.

Enable with ``executor: docker`` in the LLM profile (exported as FREEPHDLABOR_EXECUTOR=docker).
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_IMAGE = os.environ.get("FREEPHDLABOR_KERNEL_IMAGE", "freephdlabor-kernel")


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
):
    """Return a configured ``DockerExecutor`` with the workspace mounted read-write."""
    from smolagents import DockerExecutor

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
        additional_imports=list(additional_authorized_imports or []),
        logger=logger,
        image_name=image_name,
        build_new_image=build_new_image,
        container_run_kwargs=run_kwargs,
        dockerfile_content=_dockerfile_content(),
    )
    executor.workspace_dir = workspace_abs
    executor.container_workspace = container_path
    return executor
