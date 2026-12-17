"""
Model factory: per-role LLM construction from a YAML profile, open-weight models only.

Replaces the proprietary-only routing in ``utils.create_model``. Every role (manager,
ideation, experimentation, writeup, reviewer, ...) resolves to an *endpoint* (a locally
served OpenAI-compatible server: Ollama, vLLM, llama.cpp, SGLang, ...) plus a model name.

Profile file layout (``configs/llm/<profile>.yaml``)::

    open_only: true                 # refuse proprietary providers (default true)
    executor: local                 # local | docker  (agent code execution)
    endpoints:
      ollama:
        provider: ollama            # ollama | vllm | openai_compatible
        api_base: http://127.0.0.1:11434
      vllm:
        provider: vllm
        api_base: http://10.0.0.5:8000/v1
        api_key: EMPTY
    roles:
      default:                      # every role inherits from default
        endpoint: ollama
        model: qwen3:4b
        context_length: 32768
        max_tokens: 4096
        temperature: 0.6
        family: qwen                # used later for "different model family" checks
      manager: {}
      reviewer: {endpoint: vllm, model: Qwen/Qwen3-14B, family: qwen}
    vlm:                            # vision-language model for figure / PDF checks
      endpoint: ollama
      model: qwen2.5vl:3b
    run_experiment_tool:            # AI-Scientist-v2 subprocess models
      endpoint: ollama
      code_model: qwen3:4b
      feedback_model: qwen3:4b
      vlm_model: qwen2.5vl:3b
      report_model: qwen3:4b

The legacy ``main_agents`` / ``run_experiment_tool`` schema of upstream freephdlabor is
still accepted (see :func:`build_role_models`) but is rejected when ``open_only`` is set
and the model is a proprietary one.
"""

from __future__ import annotations

import copy
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from smolagents import LiteLLMModel

# Roles known to the system. Unknown roles fall back to "default".
ROLES = (
    "manager",
    "ideation",
    "experimentation",
    "resource_preparation",
    "writeup",
    "reviewer",
    "proofreading",
    # roles introduced by the open-research-organisation design (Phase 2+)
    "proposer",
    "ranker",
    "pi",
    "literature",
    "computational_researcher",
    "feasibility_reviewer",
    "safety_gate",
)

# provider -> LiteLLM route prefix
PROVIDER_PREFIX = {
    "ollama": "ollama_chat",
    "vllm": "hosted_vllm",
    "openai_compatible": "openai",
    "llamacpp": "openai",
    "sglang": "openai",
}

OPEN_PROVIDERS = set(PROVIDER_PREFIX)

# Name fragments that identify proprietary hosted models (refused when open_only=True).
PROPRIETARY_MARKERS = ("gpt-", "claude", "gemini", "grok", "o1-", "o3-", "o4-", "anthropic/", "openai/gpt")


class OpenOnlyViolation(RuntimeError):
    """Raised when a proprietary model/provider is requested under open_only policy."""


@dataclass
class Endpoint:
    name: str
    provider: str
    api_base: str
    api_key: str = "EMPTY"

    @property
    def litellm_prefix(self) -> str:
        return PROVIDER_PREFIX[self.provider]

    @property
    def openai_compatible_base(self) -> str:
        """Base URL usable by the plain ``openai`` client (used by the AI-Scientist subprocess)."""
        base = self.api_base.rstrip("/")
        if self.provider == "ollama" and not base.endswith("/v1"):
            return base + "/v1"
        return base


@dataclass
class RoleSpec:
    role: str
    endpoint: Endpoint
    model: str
    context_length: int = 32768
    max_tokens: int = 4096
    temperature: Optional[float] = 0.6
    family: str = "unknown"
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def litellm_model_id(self) -> str:
        return f"{self.endpoint.litellm_prefix}/{self.model}"


# Open-weight families whose names collide with proprietary markers.
OPEN_WEIGHT_EXCEPTIONS = ("gpt-oss", "gpt-neo", "gpt-j", "gpt2", "gpt-2")


def is_proprietary_model(name: str) -> bool:
    lowered = name.lower()
    if any(exc in lowered for exc in OPEN_WEIGHT_EXCEPTIONS):
        return False
    return any(marker in lowered for marker in PROPRIETARY_MARKERS)


_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def expand_env(value: str) -> str:
    """Expand ``${VAR}`` and ``${VAR:-default}`` (shell style) in config strings."""

    def repl(match: "re.Match[str]") -> str:
        name, default = match.group(1), match.group(2)
        env = os.environ.get(name)
        if env:
            return env
        return default if default is not None else match.group(0)

    return _VAR_RE.sub(repl, value)


def _merge(base: Dict[str, Any], override: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    if override:
        merged.update({k: v for k, v in override.items() if v is not None})
    return merged


def parse_endpoints(cfg: Dict[str, Any]) -> Dict[str, Endpoint]:
    endpoints: Dict[str, Endpoint] = {}
    for name, spec in (cfg.get("endpoints") or {}).items():
        provider = str(spec.get("provider", "openai_compatible")).lower()
        if provider not in PROVIDER_PREFIX:
            raise ValueError(
                f"Endpoint '{name}': unknown provider '{provider}'. "
                f"Choose one of {sorted(PROVIDER_PREFIX)}."
            )
        api_base = spec.get("api_base")
        if not api_base:
            raise ValueError(f"Endpoint '{name}' needs an api_base.")
        # allow ${ENV_VAR} indirection for hosts/keys
        api_base = expand_env(str(api_base))
        api_key = expand_env(str(spec.get("api_key", "EMPTY")))
        endpoints[name] = Endpoint(name=name, provider=provider, api_base=api_base, api_key=api_key)
    return endpoints


def parse_role_specs(cfg: Dict[str, Any], endpoints: Dict[str, Endpoint]) -> Dict[str, RoleSpec]:
    roles_cfg = cfg.get("roles") or {}
    default_cfg = roles_cfg.get("default")
    if not default_cfg:
        raise ValueError("Profile needs roles.default with at least endpoint and model.")

    open_only = bool(cfg.get("open_only", True))
    specs: Dict[str, RoleSpec] = {}
    role_names = set(ROLES) | set(roles_cfg) | {"default"}
    for role in role_names:
        merged = _merge(default_cfg, roles_cfg.get(role))
        endpoint_name = merged.get("endpoint")
        if endpoint_name not in endpoints:
            raise ValueError(f"Role '{role}' references unknown endpoint '{endpoint_name}'.")
        model = str(merged.get("model"))
        if open_only and is_proprietary_model(model):
            raise OpenOnlyViolation(
                f"Role '{role}' is configured with proprietary model '{model}' but open_only=true."
            )
        known = {"endpoint", "model", "context_length", "max_tokens", "temperature", "family"}
        specs[role] = RoleSpec(
            role=role,
            endpoint=endpoints[endpoint_name],
            model=model,
            context_length=int(merged.get("context_length", 32768)),
            max_tokens=int(merged.get("max_tokens", 4096)),
            temperature=merged.get("temperature", 0.6),
            family=str(merged.get("family", "unknown")),
            extra={k: v for k, v in merged.items() if k not in known},
        )
    return specs


DEFAULT_REQUEST_TIMEOUT = 1800  # seconds per model call; override per role with `timeout:` in the profile


def make_litellm_model(spec: RoleSpec) -> LiteLLMModel:
    """Build a smolagents ``LiteLLMModel`` for one role."""
    kwargs: Dict[str, Any] = {
        "model_id": spec.litellm_model_id,
        "api_base": spec.endpoint.api_base,
        "api_key": spec.endpoint.api_key,
        "max_tokens": spec.max_tokens,
    }
    if spec.temperature is not None:
        kwargs["temperature"] = spec.temperature
    if spec.endpoint.provider == "ollama":
        # Ollama defaults to a 4k context unless told otherwise; agents need far more.
        kwargs["num_ctx"] = spec.context_length
    extra = dict(spec.extra)
    # Local models on a V100 produce ~5 tokens/s; a thinking model can spend 10+ minutes on one reply, and
    # LiteLLM's 600 s default read timeout then aborts the step (seen as litellm.Timeout on the node).
    kwargs["timeout"] = int(extra.pop("timeout", DEFAULT_REQUEST_TIMEOUT))
    if "think" in extra:
        # Profile key `think: false` switches off the reasoning phase of hybrid models (qwen3, gpt-oss...).
        # LiteLLM maps reasoning_effort to Ollama's `think` field: "none" -> false, low/medium/high -> true.
        think = extra.pop("think")
        kwargs["reasoning_effort"] = "none" if think in (False, "false", "none", "off", 0) else (think if think in ("low", "medium", "high") else "medium")
    kwargs.update(extra)

    model = LiteLLMModel(**kwargs)
    # Metadata consumed by context_compaction.detect_runtime_context_limit
    model.context_limit = spec.context_length
    model.role = spec.role
    model.family = spec.family
    model.endpoint_name = spec.endpoint.name
    return model


class RoleModels:
    """Lazily instantiated per-role models sharing instances when specs are identical."""

    def __init__(self, specs: Dict[str, RoleSpec]):
        self.specs = specs
        self._cache: Dict[str, LiteLLMModel] = {}

    def spec(self, role: str) -> RoleSpec:
        return self.specs.get(role) or self.specs["default"]

    def get(self, role: str) -> LiteLLMModel:
        spec = self.spec(role)
        key = (spec.litellm_model_id, spec.endpoint.api_base, spec.context_length, spec.max_tokens, str(spec.temperature), str(sorted(spec.extra.items())))
        key_str = "|".join(map(str, key))
        if key_str not in self._cache:
            self._cache[key_str] = make_litellm_model(spec)
        return self._cache[key_str]

    def describe(self) -> str:
        lines = []
        for role in sorted(self.specs):
            s = self.specs[role]
            lines.append(f"  {role:<24} {s.litellm_model_id:<45} @ {s.endpoint.api_base}  ctx={s.context_length}")
        return "\n".join(lines)


def resolve_profile_path(profile: str, repo_root: Optional[str] = None) -> str:
    if os.path.isfile(profile):
        return profile
    root = repo_root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidate = os.path.join(root, "configs", "llm", f"{profile}.yaml")
    if os.path.isfile(candidate):
        return candidate
    raise FileNotFoundError(f"No LLM profile found for '{profile}' (looked at {candidate}).")


def load_profile(profile: str, repo_root: Optional[str] = None) -> Dict[str, Any]:
    import yaml

    path = resolve_profile_path(profile, repo_root)
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg["_path"] = path
    return cfg


def build_role_models(cfg: Dict[str, Any]) -> RoleModels:
    """Build :class:`RoleModels` from a profile dict (new schema) or the legacy upstream schema."""
    if "roles" in cfg:
        endpoints = parse_endpoints(cfg)
        specs = parse_role_specs(cfg, endpoints)
        return RoleModels(specs)

    # ---- legacy upstream schema: main_agents.model applies to every role -------------
    legacy = cfg.get("main_agents") or {}
    model_name = legacy.get("model")
    if not model_name:
        raise ValueError("LLM config has neither 'roles' (new schema) nor 'main_agents.model' (legacy).")
    if bool(cfg.get("open_only", True)) and is_proprietary_model(model_name):
        raise OpenOnlyViolation(
            f"Legacy config requests proprietary model '{model_name}'. Set open_only: false to allow it "
            "(this violates the open-source-only policy of this fork)."
        )
    from .legacy_models import create_model  # legacy router, kept for backwards compatibility

    legacy_model = create_model(
        model_name,
        legacy.get("reasoning_effort", "medium"),
        legacy.get("verbosity", "medium"),
        legacy.get("budget_tokens"),
    )

    class _Fixed(RoleModels):
        def get(self, role: str):  # noqa: D401
            return legacy_model

    endpoint = Endpoint(name="legacy", provider="openai_compatible", api_base="", api_key="")
    spec = RoleSpec(role="default", endpoint=endpoint, model=model_name, context_length=getattr(legacy_model, "context_limit", 128000))
    return _Fixed({"default": spec})


def experiment_tool_env(cfg: Dict[str, Any], endpoints: Optional[Dict[str, Endpoint]] = None) -> Dict[str, str]:
    """Environment variables for the AI-Scientist-v2 subprocess (RunExperimentTool)."""
    exp = cfg.get("run_experiment_tool") or {}
    env: Dict[str, str] = {}
    if not exp:
        return env
    endpoints = endpoints if endpoints is not None else parse_endpoints(cfg)
    ep = endpoints.get(exp.get("endpoint", ""))
    if ep is None and "roles" in cfg:
        # default to the role default endpoint
        default_ep = (cfg["roles"].get("default") or {}).get("endpoint")
        ep = endpoints.get(default_ep)
    if ep is not None:
        env["RUN_EXPERIMENT_API_BASE"] = ep.openai_compatible_base
        env["RUN_EXPERIMENT_API_KEY"] = ep.api_key
        env["RUN_EXPERIMENT_PROVIDER"] = ep.provider
    for key, var in (
        ("code_model", "RUN_EXPERIMENT_CODE_MODEL"),
        ("feedback_model", "RUN_EXPERIMENT_FEEDBACK_MODEL"),
        ("vlm_model", "RUN_EXPERIMENT_VLM_MODEL"),
        ("report_model", "RUN_EXPERIMENT_REPORT_MODEL"),
        ("reasoning_effort", "RUN_EXPERIMENT_REASONING_EFFORT"),
    ):
        if key in exp and exp[key] is not None:
            env[var] = str(exp[key])
    # The runner talks to the server directly, so the role defaults the agents get through LiteLLM (timeout, think)
    # have to be handed over explicitly; a value under run_experiment_tool wins.
    default_role = (cfg.get("roles") or {}).get("default") or {}
    timeout = exp.get("timeout", default_role.get("timeout"))
    if timeout is not None:
        env["RUN_EXPERIMENT_TIMEOUT"] = str(timeout)
    think = exp.get("think", default_role.get("think"))
    if think is not None:
        env["RUN_EXPERIMENT_THINK"] = "1" if think else "0"
    gpu_ids = exp.get("gpu_ids") or []
    if not isinstance(gpu_ids, (list, tuple)):
        raise ValueError("run_experiment_tool.gpu_ids must be a list of GPU indices")
    env["RUN_EXPERIMENT_GPU_IDS"] = ",".join(str(int(g)) for g in gpu_ids)
    if bool(cfg.get("open_only", True)):
        for var in ("RUN_EXPERIMENT_CODE_MODEL", "RUN_EXPERIMENT_FEEDBACK_MODEL", "RUN_EXPERIMENT_VLM_MODEL", "RUN_EXPERIMENT_REPORT_MODEL"):
            if var in env and is_proprietary_model(env[var]):
                raise OpenOnlyViolation(f"run_experiment_tool.{var.lower()} is proprietary: {env[var]}")
    return env


def vlm_env(cfg: Dict[str, Any], endpoints: Optional[Dict[str, Endpoint]] = None) -> Dict[str, str]:
    """Environment variables consumed by the VLM tools (freephdlabor.llm.create_vlm_client)."""
    vlm = cfg.get("vlm") or {}
    if not vlm:
        return {}
    endpoints = endpoints if endpoints is not None else parse_endpoints(cfg)
    ep = endpoints.get(vlm.get("endpoint", ""))
    if ep is None:
        raise ValueError(f"vlm.endpoint '{vlm.get('endpoint')}' is not a defined endpoint.")
    model = str(vlm.get("model"))
    if bool(cfg.get("open_only", True)) and is_proprietary_model(model):
        raise OpenOnlyViolation(f"vlm.model is proprietary: {model}")
    return {
        "FREEPHDLABOR_VLM_MODEL": model,
        "FREEPHDLABOR_VLM_API_BASE": ep.openai_compatible_base,
        "FREEPHDLABOR_VLM_API_KEY": ep.api_key,
        "FREEPHDLABOR_VLM_MAX_TOKENS": str(vlm.get("max_tokens", 2048)),
    }


def apply_profile_env(cfg: Dict[str, Any]) -> Dict[str, str]:
    """Export every env var the subprocesses/tools need. Returns what was set."""
    endpoints = parse_endpoints(cfg) if "endpoints" in cfg else {}
    env: Dict[str, str] = {}
    env.update(experiment_tool_env(cfg, endpoints))
    env.update(vlm_env(cfg, endpoints))
    if "roles" in cfg and endpoints:
        # OpenDeepSearch (web_search tool) calls LiteLLM directly; point it at the literature role's model
        specs = parse_role_specs(cfg, endpoints)
        lit = specs.get("literature") or specs["default"]
        env["LITELLM_SEARCH_MODEL_ID"] = lit.litellm_model_id
        env["LITELLM_SEARCH_API_BASE"] = lit.endpoint.api_base
        env["LITELLM_SEARCH_API_KEY"] = lit.endpoint.api_key
    executor = str(cfg.get("executor", "local")).lower()
    if executor not in ("local", "docker"):
        raise ValueError("executor must be 'local' or 'docker'")
    env["FREEPHDLABOR_EXECUTOR"] = executor
    env["FREEPHDLABOR_OPEN_ONLY"] = "1" if bool(cfg.get("open_only", True)) else "0"
    # ICML .sty/.bst files the resource-preparation agent copies into paper_workspace (the prompt used to hard-code
    # the upstream authors' cluster path)
    env["FREEPHDLABOR_LATEX_TEMPLATES"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "toolkits", "writeup")
    # Allow-listed runtime installs for the experiment environment (InstallPackageTool). Empty = installs disabled.
    exp_env = cfg.get("experiment_env") or {}
    installable = exp_env.get("installable_packages") or []
    if not isinstance(installable, (list, tuple)):
        raise ValueError("experiment_env.installable_packages must be a list of package names")
    env["FREEPHDLABOR_INSTALLABLE_PACKAGES"] = ",".join(str(p).strip() for p in installable if str(p).strip())
    env["FREEPHDLABOR_TORCH_INDEX_URL"] = str(exp_env.get("torch_index_url") or "")
    for k, v in env.items():
        os.environ[k] = v
    return env
