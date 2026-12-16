"""Shim that gives the tree search the shared experiment-environment helpers from the freephdlabor package.

The runner is launched as a subprocess with the run directory as cwd, so the repository root is not
necessarily importable; add it when needed. Everything in ``experiment_env`` is stdlib-only.
"""
from __future__ import annotations

import logging
import os
import sys

logger = logging.getLogger("ai-scientist")

try:  # pragma: no cover - exercised on the node, where the venv has freephdlabor installed
    from freephdlabor.toolkits.experiment_env import (  # noqa: F401
        environment_prompt,
        failure_report,
        missing_module_from,
        write_failure_file,
    )
except ImportError:  # pragma: no cover
    _ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
    if _ROOT not in sys.path:
        sys.path.insert(0, _ROOT)
    from freephdlabor.toolkits.experiment_env import (  # noqa: F401
        environment_prompt,
        failure_report,
        missing_module_from,
        write_failure_file,
    )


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
