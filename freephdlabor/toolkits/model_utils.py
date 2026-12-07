"""
Model utilities for tools to ensure they receive raw LiteLLMModel instances.

This module provides utilities to extract raw LiteLLMModel from LoggingLiteLLMModel
wrappers, ensuring tools always work with the raw model interface.
"""


def get_raw_model(model):
    """
    Extract raw LiteLLMModel from LoggingLiteLLMModel wrapper if needed.
    
    LoggingLiteLLMModel is designed for agent LLM call logging and expects
    ChatMessage objects. Tools typically work with dict messages and should
    use the raw LiteLLMModel interface.
    
    Args:
        model: Either a raw LiteLLMModel or LoggingLiteLLMModel wrapper
        
    Returns:
        Raw LiteLLMModel instance
    """
    if model is None:
        return None
        
    # Check if this is a LoggingLiteLLMModel wrapper
    if hasattr(model, 'model') and hasattr(model, 'agent_context'):
        return model.model  # Return the wrapped LiteLLMModel
        
    return model  # Already raw model


def chat_message(role, text: str):
    """
    Build a smolagents ChatMessage whose content is in the list form every backend accepts.

    smolagents' `get_clean_message_list` reads `message.content[0]["text"]` when the model flattens
    messages to text (every `ollama_chat/...` model does). A plain-string `content` then fails with
    "string indices must be integers, not 'str'", which is how GenerateIdeaTool/RefineIdeaTool
    silently returned {"error": ...} on the first Ollama runs. Tools must build messages with this.
    """
    from smolagents.models import ChatMessage

    return ChatMessage(role=role, content=[{"type": "text", "text": text}])
