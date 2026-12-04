"""
Tiny end-to-end plumbing check: build the full multi-agent system from the active profile and
run the ManagerAgent on a trivial file task for a few steps. Verifies smolagents/LiteLLM/local
model integration without waiting for a real research run.

    python scripts/tiny_run.py [--profile dev] [--max-steps 4]
"""

from __future__ import annotations

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

TASK = (
    "This is a plumbing test, not a research task. Do NOT call any managed agent. "
    "Using your file tools, create a file named plumbing_check.md in the workspace root containing exactly the "
    "line 'plumbing ok', then verify it exists with ListDir, then call final_answer('PLUMBING_OK')."
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default=None)
    parser.add_argument("--max-steps", type=int, default=4)
    args = parser.parse_args()

    from dotenv import load_dotenv

    load_dotenv(os.path.join(ROOT, ".env"), override=False)
    import litellm

    litellm.drop_params = True

    from freephdlabor.config import load_llm_config
    from freephdlabor.interpreters import WorkspacePythonExecutor
    from freephdlabor.model_factory import apply_profile_env, build_role_models
    from freephdlabor.utils import initialize_agent_system

    cfg = load_llm_config(profile=args.profile)
    role_models = build_role_models(cfg)
    apply_profile_env(cfg)

    workspace = os.path.join(ROOT, "results", f"tiny_run_{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(workspace, exist_ok=True)
    essential_imports = ["json", "os", "sys", "datetime", "pathlib", "shutil", "yaml"]
    executor = WorkspacePythonExecutor(workspace_dir=workspace, additional_authorized_imports=essential_imports)

    t0 = time.time()
    manager = initialize_agent_system(
        model=role_models,
        workspace_dir=workspace,
        workspace_interpreter=executor,
        essential_imports=essential_imports,
        interrupt_callback=lambda *a, **k: None,
    )
    print(f"system built in {time.time() - t0:.1f}s; workspace={workspace}")

    t0 = time.time()
    result = manager.run(TASK, max_steps=args.max_steps)
    print(f"\nmanager finished in {time.time() - t0:.0f}s")
    print("RESULT:", result)
    target = os.path.join(workspace, "plumbing_check.md")
    exists = os.path.isfile(target)
    print("plumbing_check.md exists:", exists, "| content:", open(target, encoding="utf-8").read().strip() if exists else None)
    log = os.path.join(workspace, "agent_llm_calls.jsonl")
    if os.path.isfile(log):
        print("LLM calls logged:", sum(1 for _ in open(log, encoding="utf-8")))
    return 0 if exists else 1


if __name__ == "__main__":
    sys.exit(main())
