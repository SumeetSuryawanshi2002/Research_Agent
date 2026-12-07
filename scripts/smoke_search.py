"""
Smoke-test the web-search stack (SearXNG -> crawl4ai scraping -> reranking -> local LLM summary).

    python scripts/smoke_search.py                      # default query
    python scripts/smoke_search.py "query" --no-pro     # search + summarise without scraping/reranking

Requires: SEARXNG_INSTANCE_URL in .env, the 'search' extra (crawl4ai + `crawl4ai-setup`), an embedding
model in Ollama for ODS_RERANKER=ollama (default qwen3-embedding:0.6b), and the active LLM profile.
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
    parser.add_argument("query", nargs="?", default="What is the Tesla V100 compute capability and does it support bfloat16?")
    parser.add_argument("--no-pro", action="store_true", help="skip scraping + reranking (search snippets only)")
    parser.add_argument("--profile", default=None)
    args = parser.parse_args()

    from dotenv import load_dotenv

    load_dotenv(os.path.join(ROOT, ".env"), override=False)
    import litellm

    litellm.drop_params = True
    from freephdlabor.config import load_llm_config
    from freephdlabor.model_factory import apply_profile_env, build_role_models

    cfg = load_llm_config(profile=args.profile)
    role_models = build_role_models(cfg)
    apply_profile_env(cfg)

    import freephdlabor.utils  # noqa: F401  (package import order)
    from freephdlabor.toolkits.general_tools.open_deep_search.ods_tool import OpenDeepSearchTool

    print(f"provider env: SEARXNG_INSTANCE_URL={os.getenv('SEARXNG_INSTANCE_URL')!r}  SERPER_API_KEY={'set' if os.getenv('SERPER_API_KEY') else 'unset'}")
    print(f"reranker: {os.getenv('ODS_RERANKER', 'ollama')}  embed model: {os.getenv('ODS_EMBED_MODEL', 'qwen3-embedding:0.6b')}")
    tool = OpenDeepSearchTool(model_name=role_models.spec("literature").litellm_model_id)
    if not tool.configured:
        print(f"❌ search backend not configured: {tool.unavailable_reason()}")
        return 1
    tool._build()
    agent = tool.search_tool

    t0 = time.time()
    if args.no_pro:
        result = agent.serp_search.get_sources(args.query)
        if result.failed:
            print(f"❌ search failed: {result.error}")
            return 1
        hits = result.data.get("organic", []) if isinstance(result.data, dict) else result.data
        print(f"✅ {len(hits)} results in {time.time() - t0:.1f}s")
        for h in hits[:5]:
            print(f"  - {h.get('title')!r} {h.get('link')}")
        return 0

    try:
        answer = agent.ask_sync(args.query, max_sources=2, pro_mode=True)
    except Exception as exc:  # noqa: BLE001
        print(f"❌ pro-mode search failed: {type(exc).__name__}: {exc}")
        return 1
    if answer.startswith("Web search failed"):
        print(f"❌ {answer}")
        return 1
    print(f"✅ answered in {time.time() - t0:.1f}s:\n{answer[:1500]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
