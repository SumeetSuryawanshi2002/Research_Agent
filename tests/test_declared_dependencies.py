"""Every third-party package the agent package imports at load time must be declared in pyproject.toml.

Guards against the fresh-venv failure seen on the V100 node (langchain_text_splitters was undeclared)."""

import re
import sys
from importlib.metadata import packages_distributions
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_import_time_dependencies_are_declared():
    import freephdlabor.utils  # noqa: F401

    loaded = {m.split(".")[0] for m in sys.modules}
    stdlib = set(sys.stdlib_module_names) | {"__future__", "_distutils_hack"}
    local = {"freephdlabor", "ui", "scripts", "tests", "ai_scientist", "external_tools", "conftest", "launch_multiagent"}
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8").lower()
    dists = packages_distributions()
    # smolagents[litellm,docker,mcp] etc. pull their own trees; only check what the *code* names directly
    direct = set()
    for path in (ROOT / "freephdlabor").rglob("*.py"):
        text = path.read_text(encoding="utf-8", errors="replace")
        for m in re.findall(r"^\s*(?:import|from)\s+([A-Za-z_][A-Za-z0-9_]*)", text, flags=re.M):
            direct.add(m)
    def canon(text: str) -> str:
        return text.lower().replace("_", "-").replace(".", "-")

    declared = set(re.findall(r'"([a-z0-9][a-z0-9_.-]*)', canon(pyproject)))
    missing = []
    for name in sorted(direct & loaded):
        if name in stdlib or name in local or name.startswith("_"):
            continue
        candidates = [canon(d) for d in dists.get(name, [name])]
        if not any(c in declared for c in candidates):
            missing.append((name, candidates))
    # transitive deps of declared packages that the code also imports directly are acceptable only if declared
    assert not missing, f"imported at load time but not in pyproject.toml: {missing}"
