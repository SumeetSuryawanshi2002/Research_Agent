"""
Configuration loading for freephdlabor.

Two schemas are accepted:

* **profile schema** (this fork): ``.llm_config.yaml`` holds ``profile: <name>``; the profile
  file ``configs/llm/<name>.yaml`` defines endpoints and per-role models. Keys other than
  ``profile`` in ``.llm_config.yaml`` override the profile (e.g. ``executor: docker``).
* **legacy upstream schema**: ``main_agents.model`` plus ``run_experiment_tool`` block. Kept so
  old configs still load; proprietary models are refused unless ``open_only: false``.
"""

from __future__ import annotations

import functools
import os
from typing import Any, Dict, Optional

import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG_PATH = ".llm_config.yaml"
DEFAULT_PROFILE = "dev"


# Custom parameter filtering function for model-specific requirements
def filter_model_params(original_func):
    """Decorator to filter unsupported parameters for different models."""

    @functools.wraps(original_func)
    def wrapper(*args, **kwargs):
        model = kwargs.get("model", args[0] if args else "")

        # GPT-5 specific filtering (legacy; unused under open_only)
        if isinstance(model, str) and model.startswith("gpt-5"):
            unsupported_params = {
                "stop", "temperature", "top_p", "presence_penalty",
                "frequency_penalty", "logprobs", "top_logprobs",
                "logit_bias", "max_tokens",
            }
            filtered_kwargs = {k: v for k, v in kwargs.items() if k not in unsupported_params}
            if "max_tokens" in kwargs:
                filtered_kwargs["max_completion_tokens"] = kwargs["max_tokens"]
            return original_func(*args, **filtered_kwargs)

        # ---- Anthropic / Claude branch (legacy) -----------------------------------
        elif isinstance(model, str) and ("claude" in model or "anthropic" in model):
            fk = kwargs.copy()
            if "temperature" in fk and "top_p" in fk:
                fk.pop("top_p")
            budget = fk.pop("budget_tokens", None)
            thinking = fk.get("thinking")
            if budget is not None:
                if budget <= 0:
                    fk["thinking"] = {"type": "disabled"}
                else:
                    fk["thinking"] = {"type": "enabled", "budget_tokens": int(budget)}
            elif thinking is None:
                pass
            if isinstance(fk.get("thinking"), dict) and fk["thinking"].get("type") == "enabled":
                budget_tokens = int(fk["thinking"].get("budget_tokens", 0))
                margin = 2048
                mt = fk.get("max_tokens")
                if mt is None or int(mt) <= budget_tokens:
                    fk["max_tokens"] = int(budget_tokens + margin)
            return original_func(*args, **fk)

        else:
            return original_func(*args, **kwargs)

    return wrapper


def _resolve_config_path(config_path: Optional[str]) -> Optional[str]:
    path = config_path or os.environ.get("FREEPHDLABOR_LLM_CONFIG") or DEFAULT_CONFIG_PATH
    if os.path.isfile(path):
        return os.path.abspath(path)
    candidate = os.path.join(REPO_ROOT, path)
    if os.path.isfile(candidate):
        return candidate
    return None


def is_legacy_config(cfg: Dict[str, Any]) -> bool:
    return "main_agents" in cfg and "roles" not in cfg and "profile" not in cfg


def load_llm_config(profile: Optional[str] = None, config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load the effective LLM configuration.

    Precedence for the profile name: explicit ``profile`` argument > ``FREEPHDLABOR_PROFILE`` env
    > ``profile:`` key in the entry-point file > ``dev``.
    """
    from .model_factory import load_profile

    resolved = _resolve_config_path(config_path)
    entry: Dict[str, Any] = {}
    if resolved:
        with open(resolved, "r", encoding="utf-8") as f:
            entry = yaml.safe_load(f) or {}
        print(f"📖 Loaded LLM config from {resolved}")
    else:
        print(f"ℹ️ No {DEFAULT_CONFIG_PATH} found; using profile '{profile or os.environ.get('FREEPHDLABOR_PROFILE', DEFAULT_PROFILE)}'")

    if is_legacy_config(entry):
        print("⚠️ Legacy main_agents config schema detected.")
        entry.setdefault("open_only", True)
        return entry

    profile_name = profile or os.environ.get("FREEPHDLABOR_PROFILE") or entry.get("profile") or DEFAULT_PROFILE
    cfg = load_profile(profile_name, REPO_ROOT)
    # entry-point overrides (shallow) for anything except the profile pointer
    for key, value in entry.items():
        if key == "profile":
            continue
        if isinstance(value, dict) and isinstance(cfg.get(key), dict):
            cfg[key] = {**cfg[key], **value}
        else:
            cfg[key] = value
    cfg["_profile"] = profile_name
    print(f"📋 Active LLM profile: {profile_name} ({cfg.get('_path')})")
    return cfg
