"""
Legacy upstream model router for proprietary providers (OpenAI, Anthropic, Gemini, OpenRouter).

Kept only for backwards compatibility with the old `main_agents.model` config schema and
`open_only: false`. The open-source-only fork uses freephdlabor.model_factory instead.
"""

import os
from smolagents import LiteLLMModel

# Available models
AVAILABLE_MODELS = [
    # OpenAI GPT-5.x models (latest)
    "gpt-5.6",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-5.6-luna",
    "gpt-5.5",
    "gpt-5.5-pro",
    "gpt-5.4",
    "gpt-5.4-mini",
    "gpt-5.4-nano",
    "gpt-5.3-chat-latest",
    "gpt-5.2",
    "gpt-5.2-pro",
    "gpt-5.1",
    "gpt-5",
    "gpt-5-mini",
    "gpt-5-nano",
    "gpt-5-pro",
    # OpenAI reasoning models
    "o4-mini-2025-04-16",
    "o3-2025-04-16",
    "o3-pro-2025-06-10",
    # Claude models (Anthropic)
    "claude-opus-5",
    "claude-sonnet-5",
    "claude-fable-5-1",
    "claude-opus-4-7",
    "claude-sonnet-4-6",
    "claude-haiku-4-5",
    "claude-haiku-4-5-20251001",
    "claude-opus-4-6",
    "claude-sonnet-4-5",
    "claude-sonnet-4-5-20250929",
    # grok models
    "grok-4-0709",
    # Google Gemini models
    "gemini-3.1-pro-preview",
    "gemini-3.1-flash-lite-preview",
    "gemini-3-flash-preview",
    "gemini-2.5-pro",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]



def create_model(model_name, reasoning_effort="medium", verbosity="medium", budget_tokens=None):
    """Create a smolagents model based on the model name using API keys from environment variables.

    Args:
        model_name: Name of the model to create
        reasoning_effort: GPT-5 reasoning effort level (minimal, low, medium, high)
        verbosity: GPT-5 verbosity level (low, medium, high)
        budget_tokens: Claude Extended Thinking token budget (min: 1024, recommended: 16k+)
    """
    
    # Model context limits for fallback detection
    # These will be passed as custom attributes to LiteLLMModel via **kwargs
    model_context_limits = {
        # Claude models — current generation
        "claude-opus-5": 1000000,
        "claude-sonnet-5": 1000000,
        "claude-fable-5-1": 1000000,
        "claude-opus-4-7": 1000000,
        "claude-sonnet-4-6": 1000000,
        "claude-haiku-4-5": 200000,
        "claude-haiku-4-5-20251001": 200000,
        # Claude models — legacy (still callable)
        "claude-opus-4-6": 1000000,
        "claude-sonnet-4-5": 200000,
        "claude-sonnet-4-5-20250929": 200000,
        
        # OpenAI GPT-5.x models (latest)
        "gpt-5.6": 1050000,
        "gpt-5.6-sol": 1050000,
        "gpt-5.6-terra": 1050000,
        "gpt-5.6-luna": 1050000,
        "gpt-5.5": 1050000,
        "gpt-5.5-pro": 1050000,
        "gpt-5.4": 1050000,
        "gpt-5.4-mini": 272000,
        "gpt-5.4-nano": 272000,
        "gpt-5.3-chat-latest": 128000,
        "gpt-5.2": 272000,
        "gpt-5.2-pro": 272000,
        "gpt-5.1": 272000,
        "gpt-5": 272000,
        "gpt-5-mini": 272000,
        "gpt-5-nano": 272000,
        "gpt-5-pro": 272000,
        # OpenAI reasoning models
        "o3-mini": 128000,
        "o3-2025-04-16": 200000,
        "o4-mini": 128000,
        "o4-mini-2025-04-16": 200000,
        "o3-pro-2025-06-10": 200000,
        
        # Gemini models
        "gemini-3.1-pro-preview": 1048576,
        "gemini-3.1-flash-lite-preview": 1048576,
        "gemini-3-flash-preview": 1048576,
        "gemini-2.5-pro": 1048576,
        "gemini-2.5-flash": 1048576,
        "gemini-2.5-flash-lite": 1048576,

        # Grok models
        "grok-4-0709": 128000,
    }
    
    # Get context limit for this model (fallback for runtime detection)
    context_limit = model_context_limits.get(model_name, 128000)  # Default 128k
    
    if "claude" in model_name:
        # Claude models with optional Extended Thinking support
        # Note: context_limit is NOT passed to API, it's just metadata

        # Add Extended Thinking if budget_tokens is specified
        extra_kwargs = {}
        if budget_tokens is not None:
            extra_kwargs["thinking"] = {
                "type": "enabled",
                "budget_tokens": budget_tokens
            }

        return LiteLLMModel(
            model_id=f"anthropic/{model_name}",  # Explicit provider prefix for LiteLLM routing
            api_key=os.environ["ANTHROPIC_API_KEY"],
            **extra_kwargs
        )
    elif model_name.startswith("gpt-5"):
        # GPT-5 models with reasoning_effort and verbosity support
        # Global litellm.drop_params = True handles unsupported parameter filtering
        extra_kwargs = {
            "reasoning_effort": reasoning_effort,  # Required for GPT-5
            "verbosity": verbosity,  # Required for GPT-5
        }
        
        return LiteLLMModel(
            model=model_name,
            model_id=model_name,
            api_key=os.environ["OPENAI_API_KEY"],
            **extra_kwargs
        )
    elif "gpt" in model_name or model_name.startswith(("o1-", "o3-", "o4-")):
        return LiteLLMModel(
            model=model_name,
            model_id=model_name,
            api_key=os.environ["OPENAI_API_KEY"],
            context_limit=context_limit,
        )
    elif "llama" in model_name:
        return LiteLLMModel(
            model=f"openrouter/{model_name}",
            model_id=model_name,
            api_key=os.environ["OPENROUTER_API_KEY"],
            context_limit=context_limit,
        )
    elif "gemini" in model_name:
        # Add thinking budget for thinking-capable Gemini models (3.x pro, 2.5 pro)
        extra_kwargs = {"context_limit": context_limit}
        if "gemini-3" in model_name or "gemini-2.5-pro" in model_name:
            extra_kwargs["thinking_budget"] = 32768

        return LiteLLMModel(
            model=f"gemini/{model_name}",
            model_id=f"gemini/{model_name}",
            api_key=os.environ["GOOGLE_API_KEY"],
            **extra_kwargs
        )
    else:
        # Default to OpenAI-compatible
        return LiteLLMModel(
            model=model_name,
            model_id=model_name,
            api_key=os.environ.get("OPENAI_API_KEY", ""),
            context_limit=context_limit,
        )
