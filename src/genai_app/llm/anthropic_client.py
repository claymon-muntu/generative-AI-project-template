"""Claude implementation of LLMClient. The only module that imports the Anthropic SDK."""

from typing import Any

import anthropic

from genai_app.config import Settings
from genai_app.llm.types import LLMError, LLMRefusalError, LLMResponse, ToolCall, Usage

_FALLBACK_BETA = "server-side-fallback-2026-07-01"
_NO_CREDENTIALS = (
    "No Anthropic credentials found. Set ANTHROPIC_API_KEY in .env, "
    "or set GENAI_PROVIDER=fake to run offline."
)


class AnthropicClient:
    def __init__(self, settings: Settings, client: anthropic.Anthropic | None = None) -> None:
        self._settings = settings
        try:
            self._client = client or anthropic.Anthropic()
        except anthropic.CredentialsError as exc:
            raise LLMError(_NO_CREDENTIALS) from exc

    def complete(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        output_schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        output_config: dict[str, Any] = {"effort": self._settings.effort}
        if output_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": output_schema}

        request: dict[str, Any] = {
            "model": self._settings.model,
            "max_tokens": self._settings.max_tokens,
            "thinking": {"type": "adaptive"},
            "output_config": output_config,
            # Marks the frozen prefix (tools, then system) for prompt caching.
            "system": [
                {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}
            ],
            "messages": messages,
        }
        if tools:
            # Eager streaming skips server-side input validation, so tool inputs are
            # validated against their schema in agents/tools.py before anything runs.
            request["tools"] = [{**tool, "eager_input_streaming": True} for tool in tools]
        if self._settings.refusal_fallback:
            request["betas"] = [_FALLBACK_BETA]
            request["fallbacks"] = "default"

        try:
            # Streaming avoids HTTP timeouts on long generations.
            with self._client.beta.messages.stream(**request) as stream:
                message = stream.get_final_message()
        except anthropic.AuthenticationError as exc:
            raise LLMError("Anthropic rejected the credentials. Check ANTHROPIC_API_KEY.") from exc
        except anthropic.NotFoundError as exc:
            raise LLMError(f"Unknown model {self._settings.model!r}. Check GENAI_MODEL.") from exc
        except anthropic.RateLimitError as exc:
            raise LLMError("Rate limited by Anthropic after retries. Try again later.") from exc
        except anthropic.BadRequestError as exc:
            raise LLMError(f"Anthropic rejected the request: {exc.message}") from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(f"Anthropic returned HTTP {exc.status_code}.") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError("Could not reach the Anthropic API.") from exc
        except TypeError as exc:
            # Raised at request time when no credential source can be resolved.
            if "authentication" in str(exc).lower():
                raise LLMError(_NO_CREDENTIALS) from exc
            raise

        if message.stop_reason == "refusal":
            details = getattr(message, "stop_details", None)
            category = getattr(details, "category", None) or "unspecified"
            raise LLMRefusalError(f"The model declined this request (category: {category}).")

        usage = message.usage
        return LLMResponse(
            text="".join(block.text for block in message.content if block.type == "text"),
            stop_reason=message.stop_reason or "unknown",
            model=message.model,
            usage=Usage(
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cache_read_tokens=usage.cache_read_input_tokens or 0,
                cache_write_tokens=usage.cache_creation_input_tokens or 0,
            ),
            tool_calls=[
                ToolCall(id=block.id, name=block.name, input=block.input)
                for block in message.content
                if block.type == "tool_use"
            ],
            content=list(message.content),
        )
