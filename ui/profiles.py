"""Profile (role → model) management for the control panel. Reuses freephdlabor.model_factory for validation."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from freephdlabor import model_factory as mf  # noqa: E402

PROFILES_DIR = ROOT / "configs" / "llm"
ENTRY = ROOT / ".llm_config.yaml"
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

# Roles the current agent system instantiates, in display order, with what each one does.
ROLE_INFO = [
    ("default", "Fallback for every role without its own entry"),
    ("manager", "Orchestrates the workers, owns the task"),
    ("ideation", "Generates and refines research ideas"),
    ("experimentation", "Drives the AI-Scientist tree search"),
    ("resource_preparation", "Collects datasets, code, baselines"),
    ("writeup", "Writes the LaTeX paper"),
    ("reviewer", "Independent review (use a second model family)"),
    ("proofreading", "Final language pass"),
    ("literature", "Web/literature search summariser"),
]


def list_profiles() -> Dict[str, Any]:
    active = active_profile()
    names = sorted(p.stem for p in PROFILES_DIR.glob("*.yaml"))
    return {"active": active, "profiles": names}


def active_profile() -> Optional[str]:
    if not ENTRY.is_file():
        return None
    try:
        data = yaml.safe_load(ENTRY.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError:
        return None
    return data.get("profile")


def set_active_profile(name: str) -> None:
    profile_path(name)  # validates existence
    data: Dict[str, Any] = {}
    if ENTRY.is_file():
        try:
            data = yaml.safe_load(ENTRY.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError:
            data = {}
    data["profile"] = name
    ENTRY.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def profile_path(name: str, must_exist: bool = True) -> Path:
    if not NAME_RE.match(name):
        raise ValueError("invalid profile name")
    path = PROFILES_DIR / f"{name}.yaml"
    if must_exist and not path.is_file():
        raise FileNotFoundError(name)
    return path


def load_profile(name: str) -> Dict[str, Any]:
    path = profile_path(name)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {"name": name, "config": cfg, "resolved": resolve(cfg), "raw": path.read_text(encoding="utf-8")}


def resolve(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Role table with inheritance applied, plus endpoint and policy info. No network, no model objects."""
    problems: List[str] = []
    endpoints: Dict[str, Any] = {}
    roles: List[Dict[str, Any]] = []
    try:
        eps = mf.parse_endpoints(cfg)
        endpoints = {
            n: {"provider": e.provider, "api_base": e.api_base, "litellm_prefix": e.litellm_prefix, "openai_base": e.openai_compatible_base}
            for n, e in eps.items()
        }
        specs = mf.parse_role_specs(cfg, eps)
        role_cfg = cfg.get("roles") or {}
        explicit = {r for r, v in role_cfg.items() if v}  # an empty mapping is a placeholder, not an override
        for role, desc in ROLE_INFO:
            spec = specs.get(role) or specs.get("default")
            if spec is None:
                continue
            roles.append({
                "role": role,
                "description": desc,
                "inherits": role not in explicit,
                "endpoint": spec.endpoint.name,
                "model": spec.model,
                "litellm_model_id": spec.litellm_model_id,
                "context_length": spec.context_length,
                "max_tokens": spec.max_tokens,
                "temperature": spec.temperature,
                "family": spec.family,
                "proprietary": mf.is_proprietary_model(spec.model),
            })
    except Exception as exc:  # noqa: BLE001
        problems.append(str(exc))
    env: Dict[str, str] = {}
    try:
        env.update(mf.experiment_tool_env(cfg))
        env.update(mf.vlm_env(cfg))
    except Exception as exc:  # noqa: BLE001
        problems.append(str(exc))
    return {
        "open_only": bool(cfg.get("open_only", True)),
        "executor": cfg.get("executor", "local"),
        "endpoints": endpoints,
        "roles": roles,
        "vlm": cfg.get("vlm") or {},
        "run_experiment_tool": cfg.get("run_experiment_tool") or {},
        "exported_env": env,
        "problems": problems,
    }


def validate(cfg: Dict[str, Any]) -> List[str]:
    problems: List[str] = []
    if not isinstance(cfg, dict):
        return ["profile must be a mapping"]
    if "endpoints" not in cfg or "roles" not in cfg:
        problems.append("profile needs 'endpoints' and 'roles' sections")
        return problems
    if "default" not in (cfg.get("roles") or {}):
        problems.append("roles.default is required")
    try:
        mf.build_role_models(cfg)  # constructs LiteLLMModel objects; no network
        mf.experiment_tool_env(cfg)
        mf.vlm_env(cfg)
    except Exception as exc:  # noqa: BLE001
        problems.append(str(exc))
    return problems


def _header_comments(path: Path) -> str:
    if not path.is_file():
        return ""
    lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            lines.append(line)
        else:
            break
    return "\n".join(lines) + ("\n" if lines else "")


def save_profile(name: str, cfg: Dict[str, Any], allow_create: bool = True) -> Dict[str, Any]:
    path = profile_path(name, must_exist=not allow_create)
    problems = validate(cfg)
    if problems:
        raise ValueError("; ".join(problems))
    header = _header_comments(path)
    body = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True, width=120)
    path.write_text(header + body, encoding="utf-8")
    return load_profile(name)


def delete_profile(name: str) -> None:
    path = profile_path(name)
    if name == active_profile():
        raise ValueError("cannot delete the active profile")
    path.unlink()


def endpoint_models(cfg: Dict[str, Any], endpoint_name: str, timeout: float = 4.0) -> Dict[str, Any]:
    """Ask the serving endpoint which models it has loaded/pulled."""
    eps = mf.parse_endpoints(cfg)
    if endpoint_name not in eps:
        raise KeyError(endpoint_name)
    ep = eps[endpoint_name]
    models: List[Dict[str, Any]] = []
    error: Optional[str] = None
    try:
        with httpx.Client(timeout=timeout) as client:
            if ep.provider == "ollama":
                r = client.get(ep.api_base.rstrip("/") + "/api/tags")
                r.raise_for_status()
                for m in r.json().get("models", []):
                    details = m.get("details") or {}
                    models.append({
                        "name": m.get("name"),
                        "size_gb": round((m.get("size") or 0) / 1e9, 1),
                        "family": details.get("family"),
                        "parameters": details.get("parameter_size"),
                        "quant": details.get("quantization_level"),
                    })
            else:
                headers = {"Authorization": f"Bearer {ep.api_key}"} if ep.api_key else {}
                r = client.get(ep.openai_compatible_base.rstrip("/") + "/models", headers=headers)
                r.raise_for_status()
                for m in r.json().get("data", []):
                    models.append({"name": m.get("id"), "size_gb": None, "family": m.get("owned_by"), "parameters": None, "quant": None})
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"
    for m in models:
        m["proprietary"] = mf.is_proprietary_model(m["name"] or "")
    return {"endpoint": endpoint_name, "provider": ep.provider, "api_base": ep.api_base, "models": models, "error": error}


def ping_endpoint(ep: Any, timeout: float = 3.0) -> Dict[str, Any]:
    import time

    t0 = time.perf_counter()
    try:
        with httpx.Client(timeout=timeout) as client:
            if ep.provider == "ollama":
                r = client.get(ep.api_base.rstrip("/") + "/api/version")
                r.raise_for_status()
                detail = "ollama " + str(r.json().get("version", ""))
            else:
                headers = {"Authorization": f"Bearer {ep.api_key}"} if ep.api_key else {}
                r = client.get(ep.openai_compatible_base.rstrip("/") + "/models", headers=headers)
                r.raise_for_status()
                detail = f"{len(r.json().get('data', []))} models"
        return {"name": ep.name, "provider": ep.provider, "api_base": ep.api_base, "ok": True, "latency_ms": round((time.perf_counter() - t0) * 1000), "detail": detail}
    except Exception as exc:  # noqa: BLE001
        return {"name": ep.name, "provider": ep.provider, "api_base": ep.api_base, "ok": False, "latency_ms": None, "detail": f"{type(exc).__name__}: {exc}"[:200]}


def endpoints_of(cfg: Dict[str, Any]) -> List[Any]:
    try:
        return list(mf.parse_endpoints(cfg).values())
    except Exception:  # noqa: BLE001
        return []
