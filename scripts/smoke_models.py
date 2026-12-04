"""
Smoke-test every model endpoint of the active LLM profile without starting any agent.

    python scripts/smoke_models.py                 # profile from .llm_config.yaml
    python scripts/smoke_models.py --profile v100-vllm --skip-vlm

For each distinct (endpoint, model) pair used by a role it sends one short chat request through
the same smolagents LiteLLMModel the agents use, then pings the VLM and the experiment-tool
endpoint through the plain OpenAI client the AI-Scientist subprocess uses.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default=None)
    parser.add_argument("--skip-vlm", action="store_true")
    parser.add_argument("--skip-experiment", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=256)
    args = parser.parse_args()

    from dotenv import load_dotenv

    load_dotenv(os.path.join(ROOT, ".env"), override=False)

    import litellm
    from smolagents import ChatMessage, MessageRole

    from freephdlabor.config import load_llm_config
    from freephdlabor.model_factory import apply_profile_env, build_role_models, is_proprietary_model

    litellm.drop_params = True
    cfg = load_llm_config(profile=args.profile)
    role_models = build_role_models(cfg)
    env = apply_profile_env(cfg)
    print("Role map:\n" + role_models.describe())

    failures = 0
    seen = set()
    for role in sorted(role_models.specs):
        spec = role_models.spec(role)
        key = (spec.endpoint.api_base, spec.model)
        if key in seen:
            continue
        seen.add(key)
        assert not is_proprietary_model(spec.model), spec.model
        model = role_models.get(role)
        model.kwargs["max_tokens"] = args.max_tokens
        t0 = time.time()
        try:
            reply = model.generate(
                [ChatMessage(role=MessageRole.USER, content=[{"type": "text", "text": "Reply with the single word OK and nothing else. /no_think"}])]
            )
            text = reply.content if isinstance(reply.content, str) else str(reply.content)
            print(f"✅ {spec.litellm_model_id:<45} {time.time() - t0:5.1f}s  -> {text.strip()[:80]!r}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"❌ {spec.litellm_model_id:<45} {exc}")

    import openai

    if not args.skip_experiment and env.get("RUN_EXPERIMENT_API_BASE"):
        client = openai.OpenAI(base_url=env["RUN_EXPERIMENT_API_BASE"], api_key=env.get("RUN_EXPERIMENT_API_KEY", "EMPTY"))
        model_name = env.get("RUN_EXPERIMENT_CODE_MODEL")
        t0 = time.time()
        try:
            r = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": "Reply with the single word OK. /no_think"}],
                max_tokens=args.max_tokens,
                temperature=0,
            )
            print(f"✅ experiment endpoint {env['RUN_EXPERIMENT_API_BASE']} {model_name} {time.time() - t0:5.1f}s -> {(r.choices[0].message.content or '').strip()[:60]!r}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"❌ experiment endpoint {model_name}: {exc}")

    if not args.skip_vlm and env.get("FREEPHDLABOR_VLM_API_BASE"):
        client = openai.OpenAI(base_url=env["FREEPHDLABOR_VLM_API_BASE"], api_key=env.get("FREEPHDLABOR_VLM_API_KEY", "EMPTY"))
        model_name = env["FREEPHDLABOR_VLM_MODEL"]
        # 64x64 solid red PNG: vision models tile images into 14-16 px patches, so a 1x1 image is a degenerate
        # input that can crash the preprocessor (seen with qwen3-vl on Ollama 0.22).
        png_b64 = (
            "iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAS0lEQVR42u3PQQkAAAgAsetfWiP4FgYrsKZeS0BAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEDgsqnc8OJg6Ln3AAAAAElFTkSuQmCC"
        )
        t0 = time.time()
        try:
            r = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": [
                    {"type": "text", "text": "What colour is this image? One word."},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
                ]}],
                max_tokens=args.max_tokens,
            )
            print(f"✅ VLM {model_name} {time.time() - t0:5.1f}s -> {(r.choices[0].message.content or '').strip()[:60]!r}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"❌ VLM {model_name}: {exc}  (pull it first, e.g. `ollama pull {model_name}`)")

    print(f"\n{'All endpoints answered.' if failures == 0 else f'{failures} endpoint(s) failed.'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
