"""Shim that gives the tree search the shared experiment-environment helpers from the freephdlabor package.

The runner is a subprocess with the run directory as cwd; ``experiment_env.py`` is stdlib-only and is loaded by
file path so nothing from the ``freephdlabor`` package (agents, smolagents, LiteLLM) is imported here.
"""
from __future__ import annotations

import logging
import os
import sys

logger = logging.getLogger("ai-scientist")

# Load experiment_env.py by file path, NOT through `import freephdlabor.toolkits...`: importing that package runs
# freephdlabor/toolkits/__init__.py, which imports the whole agent tree and is circular inside the runner subprocess
# (eighth V100 run: every launch died with "cannot import name 'GenerateIdeaTool' from partially initialized module").
_ENV_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "freephdlabor", "toolkits", "experiment_env.py")
)


def _load_experiment_env():
    import importlib.util

    spec = importlib.util.spec_from_file_location("_freephdlabor_experiment_env", _ENV_PATH)
    if spec is None or spec.loader is None:  # pragma: no cover
        raise ImportError(f"experiment_env.py not found at {_ENV_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(spec.name, module)
    spec.loader.exec_module(module)
    return module


_env = _load_experiment_env()
environment_prompt = _env.environment_prompt
failure_report = _env.failure_report
missing_module_from = _env.missing_module_from
write_failure_file = _env.write_failure_file


class EnvironmentFailure(RuntimeError):
    """Raised by the tree search when every attempt dies on the same missing module."""

    def __init__(self, module: str, attempts: int):
        self.module = module
        self.attempts = attempts
        super().__init__(failure_report(module, attempts)["summary"])


def shared_missing_module(nodes, min_attempts: int = 2):
    """Return the module name when >= ``min_attempts`` nodes failed on the same missing import and none succeeded."""
    if any(not getattr(n, "is_buggy", True) for n in nodes):
        return None
    modules = [missing_module_from(getattr(n, "exc_type", None), getattr(n, "term_out", "")) for n in nodes]
    modules = [m for m in modules if m]
    if len(modules) < min_attempts:
        return None
    first = modules[0]
    return first if all(m == first for m in modules) else None


def stop_on_environment_failure(nodes) -> None:
    """Raise EnvironmentFailure when every attempt so far died on the same missing module.

    A ModuleNotFoundError is not a code bug: no rewrite of the script can fix it, so the debug loop would burn every
    remaining step producing the same traceback (ten nodes, 1.5 h, on the seventh V100 run). The report is written
    to FREEPHDLABOR_ENV_FAILURE_FILE (set by RunExperimentTool) so the tool can return a specific failure.
    """
    module = shared_missing_module(nodes)
    if not module:
        return
    attempts = len(nodes)
    failure_file = os.environ.get("FREEPHDLABOR_ENV_FAILURE_FILE")
    if failure_file:
        try:
            write_failure_file(failure_file, module, attempts)
        except OSError as exc:  # pragma: no cover
            logger.error(f"Could not write environment failure file {failure_file}: {exc}")
    print(
        f"ENVIRONMENT FAILURE: all {attempts} attempts failed with ModuleNotFoundError '{module}'. "
        "Stopping the tree search; install the package and re-run.",
        flush=True,
    )
    raise EnvironmentFailure(module, attempts)
