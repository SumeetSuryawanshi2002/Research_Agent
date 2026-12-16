"""
InstallPackageTool: the one sanctioned way for the experimentation agent to add a package.

Why a tool and not `pip` in agent code: the agents' interpreter blocks subprocess/os.system on purpose, and an
unconstrained install is a supply-chain and network-egress risk. This tool enforces the policy outside the
model: only names from the profile's ``experiment_env.installable_packages`` allow-list, torch-family packages
from the pinned CUDA index with torch itself pinned to the installed version, everything logged to the
workspace. With an empty allow-list the tool refuses every request.
"""
from __future__ import annotations

import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import time
from typing import Dict, List, Optional

from smolagents import Tool

from .experiment_env import import_name_for, is_installed, normalise_name

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_TORCH_FAMILY = {"torch", "torchvision", "torchaudio"}
INSTALL_TIMEOUT = 1800  # s; torchvision on the CUDA index is a large wheel


def allowed_packages(env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """normalised name -> requirement spec, from FREEPHDLABOR_INSTALLABLE_PACKAGES (comma separated)."""
    raw = (env if env is not None else os.environ).get("FREEPHDLABOR_INSTALLABLE_PACKAGES", "")
    out: Dict[str, str] = {}
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        name = re.split(r"[<>=!~\[ ;]", item, 1)[0]
        out[normalise_name(name)] = item
    return out


def build_command(spec: str, python: str, torch_index_url: str, uv: Optional[str]) -> List[str]:
    """The exact install command; pure so tests can check it without running anything."""
    name = normalise_name(re.split(r"[<>=!~\[ ;]", spec, 1)[0])
    args = [spec]
    if name in _TORCH_FAMILY:
        try:
            args.append(f"torch=={importlib.metadata.version('torch')}")  # never let the resolver swap torch
        except importlib.metadata.PackageNotFoundError:
            pass
        if torch_index_url:
            args += ["--index-url", torch_index_url]
    if uv:
        return [uv, "pip", "install", "--python", python] + args
    return [python, "-m", "pip", "install"] + args


class InstallPackageTool(Tool):
    name = "install_package"
    description = (
        "Install ONE Python package into the experiment environment. Only packages on the profile's allow-list "
        "(experiment_env.installable_packages) are accepted; anything else is refused. Use it when "
        "RunExperimentTool returns status 'preflight_failed' or 'environment_failure' naming a missing package. "
        "Returns a JSON string with status 'installed', 'already_installed', 'refused' or 'failed'."
    )
    inputs = {
        "package": {
            "type": "string",
            "description": "Distribution name as on PyPI, e.g. 'torchvision' or 'scikit-learn'. No version specifiers.",
        }
    }
    output_type = "string"

    def __init__(self, workspace_dir: Optional[str] = None, runner=None):
        super().__init__()
        self.workspace_dir = os.path.abspath(workspace_dir) if workspace_dir else None
        self._runner = runner or subprocess.run

    # ---- helpers ---------------------------------------------------------------------------------------------
    def _log(self, record: Dict[str, object]) -> None:
        if not self.workspace_dir:
            return
        log_dir = os.path.join(self.workspace_dir, "experimentation_agent")
        os.makedirs(log_dir, exist_ok=True)
        with open(os.path.join(log_dir, "package_installs.jsonl"), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

    def _result(self, status: str, package: str, **extra) -> str:
        record = {"status": status, "package": package, "time": time.strftime("%Y-%m-%d %H:%M:%S"), **extra}
        self._log(record)
        return json.dumps(record)

    # ---- tool ------------------------------------------------------------------------------------------------
    def forward(self, package: str) -> str:
        package = (package or "").strip()
        if not package or not _NAME_RE.match(package) or any(c in package for c in "<>=!~[ ;"):
            return self._result("refused", package, reason="Give a bare distribution name, e.g. 'torchvision'.")
        allowed = allowed_packages()
        if not allowed:
            return self._result(
                "refused", package,
                reason="Runtime installs are disabled in this profile (experiment_env.installable_packages is empty). "
                       "Report the missing package to the operator.",
            )
        key = normalise_name(package)
        if key not in allowed:
            return self._result(
                "refused", package,
                reason=f"'{package}' is not on the allow-list. Allowed: {', '.join(sorted(allowed))}. "
                       "Report it to the operator instead of working around this.",
            )
        if is_installed(package):
            return self._result("already_installed", package, import_name=import_name_for(package))

        spec = allowed[key]
        cmd = build_command(spec, sys.executable, os.environ.get("FREEPHDLABOR_TORCH_INDEX_URL", ""), shutil.which("uv"))
        print(f"📦 install_package: {' '.join(cmd)}", flush=True)
        try:
            proc = self._runner(cmd, capture_output=True, text=True, timeout=INSTALL_TIMEOUT, check=False)
        except subprocess.TimeoutExpired:
            return self._result("failed", package, command=" ".join(cmd), reason=f"timed out after {INSTALL_TIMEOUT} s")
        except OSError as exc:
            return self._result("failed", package, command=" ".join(cmd), reason=str(exc))
        tail = ((proc.stdout or "") + (proc.stderr or ""))[-1500:]
        if proc.returncode != 0:
            return self._result("failed", package, command=" ".join(cmd), returncode=proc.returncode, output_tail=tail)
        importlib.invalidate_caches()
        if not is_installed(package):
            return self._result("failed", package, command=" ".join(cmd),
                                reason="installer exited 0 but the module is still not importable", output_tail=tail)
        return self._result("installed", package, command=" ".join(cmd), import_name=import_name_for(package))
