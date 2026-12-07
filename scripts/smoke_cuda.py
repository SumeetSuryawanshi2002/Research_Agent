"""
Check that PyTorch can actually use the GPUs (V100 = sm_70 needs a CUDA 12.x build, see docs/DEPLOY_V100.md),
and that heavy imports work inside the agent interpreter.

    python scripts/smoke_cuda.py                 # torch build + a matmul on every visible GPU
    python scripts/smoke_cuda.py --interpreter   # also: import torch/transformers through WorkspacePythonExecutor
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--interpreter", action="store_true", help="also import torch/transformers via the agent interpreter")
    args = parser.parse_args()
    failures = 0

    if sys.version_info.releaselevel != "final" or not hasattr(sys, "get_int_max_str_digits"):
        print(f"❌ Python {sys.version.split()[0]} is a pre-release or unpatched build: torch._dynamo (and so transformers) "
              "cannot import. Rebuild the venv on a final Python 3.10-3.12 (docs/DEPLOY_V100.md, section 1).")
        failures += 1
    else:
        print(f"✅ Python {sys.version.split()[0]}")

    import torch

    cuda = torch.version.cuda or "cpu"
    print(f"torch {torch.__version__}  cuda build {cuda}  available={torch.cuda.is_available()}")
    if cuda.startswith("13"):
        print("⚠️  CUDA 13 build: no Volta (sm_70) kernels. On a V100 install torch 2.14 from the cu126 index.")
    if not torch.cuda.is_available():
        print("❌ torch.cuda.is_available() is False")
        failures += 1
    for i in range(torch.cuda.device_count()):
        name = torch.cuda.get_device_name(i)
        cap = ".".join(map(str, torch.cuda.get_device_capability(i)))
        try:
            t0 = time.time()
            a = torch.randn(2048, 2048, device=f"cuda:{i}", dtype=torch.float16)
            s = float((a @ a).float().sum())
            torch.cuda.synchronize(i)
            print(f"✅ cuda:{i} {name} (sm {cap}) matmul ok in {time.time() - t0:.2f}s (sum={s:.3g})")
        except Exception as exc:  # noqa: BLE001
            print(f"❌ cuda:{i} {name} (sm {cap}): {type(exc).__name__}: {str(exc)[:200]}")
            failures += 1

    if args.interpreter:
        import freephdlabor.utils  # noqa: F401
        from freephdlabor.interpreters import WorkspacePythonExecutor

        ex = WorkspacePythonExecutor(workspace_dir=tempfile.mkdtemp(), additional_authorized_imports=["torch", "transformers"])
        ex.send_tools({})
        checks = [
            ("import torch\nprint('torch in interpreter ok')", True),
            # smolagents walks every attribute of an imported module; for transformers 5 that loads ~100 image
            # processors (some fetch Hub metadata) and can exceed the interpreter's 30 s limit. ML imports in the
            # agent interpreter are opt-in (FREEPHDLABOR_AGENT_ML_IMPORTS=1), so this is a warning, not a failure.
            ("from transformers import AutoTokenizer\nprint('transformers in interpreter ok')", False),
        ]
        for code, required in checks:
            try:
                out = ex(code)
                print("✅", (out.logs if hasattr(out, "logs") else out[1]).strip())
            except Exception as exc:  # noqa: BLE001
                mark = "❌" if required else "⚠️ "
                print(f"{mark} interpreter: {type(exc).__name__}: {str(exc)[:300]}")
                if required:
                    failures += 1
                else:
                    print("   (transformers in the agent interpreter is optional; experiments run in their own process)")

    print("All checks passed." if not failures else f"{failures} check(s) failed.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
