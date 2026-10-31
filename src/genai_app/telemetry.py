"""OpenTelemetry spans for model calls, using the GenAI semantic conventions.

Spans are no-ops until an application configures an OpenTelemetry SDK and exporter.
Prompts and responses are deliberately left out because they can hold personal data.
"""

from typing import Any

from opentelemetry import trace

from genai_app.llm.types import LLMClient, LLMResponse

_tracer = trace.get_tracer("genai_app")


class TracedClient:
    """Wraps any LLMClient and records one span per call."""

    def __init__(self, inner: LLMClient, *, provider: str, model: str) -> None:
        self._inner = inner
        self._provider = provider
        self._model = model

    def complete(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        output_schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        with _tracer.start_as_current_span(f"chat {self._model}") as span:
            span.set_attribute("gen_ai.operation.name", "chat")
            span.set_attribute("gen_ai.provider.name", self._provider)
            span.set_attribute("gen_ai.request.model", self._model)
            response = self._inner.complete(
                system=system, messages=messages, tools=tools, output_schema=output_schema
            )
            span.set_attribute("gen_ai.response.model", response.model)
            span.set_attribute("gen_ai.response.finish_reasons", [response.stop_reason])
            span.set_attribute("gen_ai.usage.input_tokens", response.usage.total_input)
            span.set_attribute("gen_ai.usage.output_tokens", response.usage.output_tokens)
            return response
