"""Runs the real Anthropic SDK against a local stub server, so nothing is billed."""

import json
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from typing import Any

import anthropic
import pytest

from genai_app.config import Settings
from genai_app.llm.anthropic_client import AnthropicClient
from genai_app.llm.types import LLMError, LLMRefusalError

MESSAGE = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-opus-5-5",
    "content": [],
    "stop_reason": None,
    "stop_sequence": None,
    "usage": {
        "input_tokens": 10,
        "output_tokens": 0,
        "cache_read_input_tokens": 7,
        "cache_creation_input_tokens": 3,
    },
}


def stream_of(*blocks: dict[str, Any], stop_reason: str = "end_turn") -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = [{"type": "message_start", "message": MESSAGE}]
    for position, block in enumerate(blocks):
        if block["type"] == "text":
            start = {"type": "text", "text": ""}
            delta = {"type": "text_delta", "text": block["text"]}
        else:
            start = {"type": "tool_use", "id": block["id"], "name": block["name"], "input": {}}
            delta = {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
        events += [
            {"type": "content_block_start", "index": position, "content_block": start},
            {"type": "content_block_delta", "index": position, "delta": delta},
            {"type": "content_block_stop", "index": position},
        ]
    events += [
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"output_tokens": 5},
        },
        {"type": "message_stop"},
    ]
    return events


class Stub:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.headers: list[dict[str, str]] = []
        self.events: list[dict[str, Any]] = []
        self.status = 200


@pytest.fixture
def stub() -> Iterator[tuple[Stub, anthropic.Anthropic]]:
    state = Stub()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers["content-length"]))
            state.requests.append(json.loads(body))
            state.headers.append(dict(self.headers.items()))
            if state.status != 200:
                self.send_response(state.status)
                self.send_header("content-type", "application/json")
                self.end_headers()
                error = {"type": "error", "error": {"type": "api_error", "message": "stub"}}
                self.wfile.write(json.dumps(error).encode())
                return
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.end_headers()
            for event in state.events:
                self.wfile.write(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode())

        def log_message(self, *_: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    Thread(target=server.serve_forever, daemon=True).start()
    client = anthropic.Anthropic(
        api_key="test",
        base_url=f"http://127.0.0.1:{server.server_address[1]}",
        max_retries=0,
    )
    yield state, client
    server.shutdown()


def make(client: anthropic.Anthropic, **overrides: Any) -> AnthropicClient:
    return AnthropicClient(Settings(**overrides), client)


USER = [{"role": "user", "content": "hi"}]


def test_request_uses_current_api_shape(stub: tuple[Stub, anthropic.Anthropic]) -> None:
    state, client = stub
    state.events = stream_of({"type": "text", "text": "{}"})
    schema = {"type": "object", "properties": {}, "additionalProperties": False}
    tool = {"name": "t", "description": "d", "input_schema": {"type": "object"}}

    make(client, effort="high", model="claude-opus-5-5").complete(
        system="sys", messages=USER, tools=[tool], output_schema=schema
    )

    body = state.requests[0]
    assert body["model"] == "claude-opus-5-5"
    assert body["stream"] is True
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"] == {
        "effort": "high",
        "format": {"type": "json_schema", "schema": schema},
    }
    assert body["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert body["tools"][0]["eager_input_streaming"] is True
    assert body["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in state.headers[0]["anthropic-beta"]
    assert "temperature" not in body


def test_fallback_can_be_turned_off(stub: tuple[Stub, anthropic.Anthropic]) -> None:
    state, client = stub
    state.events = stream_of({"type": "text", "text": "ok"})
    make(client, refusal_fallback=False).complete(system="s", messages=USER)
    assert "fallbacks" not in state.requests[0]


def test_parses_text_tools_and_usage(stub: tuple[Stub, anthropic.Anthropic]) -> None:
    state, client = stub
    state.events = stream_of(
        {"type": "text", "text": "looking"},
        {"type": "tool_use", "id": "tu_1", "name": "search", "input": {"query": "x"}},
        stop_reason="tool_use",
    )
    response = make(client).complete(system="s", messages=USER)

    assert response.text == "looking"
    assert response.stop_reason == "tool_use"
    assert (response.tool_calls[0].name, response.tool_calls[0].input) == ("search", {"query": "x"})
    assert response.usage.cache_read_tokens == 7
    assert response.usage.total_input == 20
    assert response.usage.output_tokens == 5


def test_refusal_raises(stub: tuple[Stub, anthropic.Anthropic]) -> None:
    state, client = stub
    state.events = stream_of(stop_reason="refusal")
    with pytest.raises(LLMRefusalError):
        make(client).complete(system="s", messages=USER)


@pytest.mark.parametrize("status", [400, 401, 404, 429, 500])
def test_api_errors_become_llm_errors(
    stub: tuple[Stub, anthropic.Anthropic], status: int
) -> None:
    state, client = stub
    state.status = status
    with pytest.raises(LLMError):
        make(client).complete(system="s", messages=USER)
