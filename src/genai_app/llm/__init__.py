"""Model access. Application code calls get_client() and depends only on LLMClient."""

from genai_app.config import Settings, get_settings
from genai_app.llm.types import LLMClient, LLMError, LLMRefusalError, LLMResponse, ToolCall, Usage
from genai_app.telemetry import TracedClient

__all__ = [
    "LLMClient",
    "LLMError",
    "LLMRefusalError",
    "LLMResponse",
    "ToolCall",
    "Usage",
    "get_client",
]


def get_client(settings: Settings | None = None) -> LLMClient:
    settings = settings or get_settings()
    inner: LLMClient
    if settings.provider == "fake":
        from genai_app.llm.fake import FakeLLMClient

        inner = FakeLLMClient()
    else:
        from genai_app.llm.anthropic_client import AnthropicClient

        inner = AnthropicClient(settings)
    return TracedClient(inner, provider=settings.provider, model=settings.model)
