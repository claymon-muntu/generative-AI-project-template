from typing import Any

from pydantic import BaseModel

from genai_app.agents.loop import run_agent
from genai_app.agents.tools import Tool, search_documents_tool
from genai_app.config import RAW_DATA_DIR
from genai_app.llm.fake import FakeLLMClient
from genai_app.llm.types import LLMResponse, ToolCall, Usage
from genai_app.rag.index import build_index


class EchoInput(BaseModel):
    value: str


class Scripted:
    """Replays responses in order and records the messages it was sent."""

    def __init__(self, *responses: LLMResponse) -> None:
        self.responses = list(responses)
        self.seen: list[list[dict[str, Any]]] = []

    def complete(self, *, messages: list[dict[str, Any]], **_: Any) -> LLMResponse:
        self.seen.append(list(messages))
        return self.responses.pop(0)


def calling(*calls: ToolCall, tokens: int = 0) -> LLMResponse:
    return LLMResponse(
        text="",
        stop_reason="tool_use",
        model="stub",
        tool_calls=list(calls),
        usage=Usage(input_tokens=tokens),
    )


DONE = LLMResponse(text="done", stop_reason="end_turn", model="stub")


def echo_tool(calls: list[str], *, requires_approval: bool = False) -> Tool:
    def run(parsed: EchoInput) -> str:
        calls.append(parsed.value)
        return parsed.value

    return Tool("echo", "Echo", EchoInput, run, requires_approval=requires_approval)


def last_results(client: Scripted) -> list[dict[str, Any]]:
    return client.seen[-1][-1]["content"]


def test_agent_searches_then_answers_offline() -> None:
    result = run_agent(
        "How long does express shipping take?",
        client=FakeLLMClient(),
        system="s",
        tools=[search_documents_tool(build_index(RAW_DATA_DIR))],
    )
    assert result.stopped == "completed"
    assert result.turns == 2
    assert "two business days" in result.text


def test_parallel_results_share_one_message() -> None:
    calls: list[str] = []
    client = Scripted(
        calling(ToolCall("1", "echo", {"value": "a"}), ToolCall("2", "echo", {"value": "b"})), DONE
    )
    run_agent("t", client=client, system="s", tools=[echo_tool(calls)])
    assert calls == ["a", "b"]
    assert [r["tool_use_id"] for r in last_results(client)] == ["1", "2"]


def test_tool_needing_approval_does_not_run_by_default() -> None:
    calls: list[str] = []
    client = Scripted(calling(ToolCall("1", "echo", {"value": "a"})), DONE)
    run_agent("t", client=client, system="s", tools=[echo_tool(calls, requires_approval=True)])
    assert calls == []
    assert last_results(client)[0]["is_error"] is True


def test_approver_can_allow_a_tool() -> None:
    calls: list[str] = []
    client = Scripted(calling(ToolCall("1", "echo", {"value": "a"})), DONE)
    run_agent(
        "t",
        client=client,
        system="s",
        tools=[echo_tool(calls, requires_approval=True)],
        approve=lambda _: True,
    )
    assert calls == ["a"]


def test_invalid_input_goes_back_to_the_model_as_an_error() -> None:
    calls: list[str] = []
    client = Scripted(calling(ToolCall("1", "echo", {"wrong": 1})), DONE)
    run_agent("t", client=client, system="s", tools=[echo_tool(calls)])
    assert calls == []
    assert last_results(client)[0]["is_error"] is True


def test_truncated_output_never_runs_tools() -> None:
    calls: list[str] = []
    truncated = LLMResponse(
        text="",
        stop_reason="max_tokens",
        model="stub",
        tool_calls=[ToolCall("1", "echo", {"value": "partial"})],
    )
    result = run_agent("t", client=Scripted(truncated), system="s", tools=[echo_tool(calls)])
    assert result.stopped == "output_truncated"
    assert calls == []


def test_max_turns_stops_a_runaway_loop() -> None:
    client = Scripted(*[calling(ToolCall(str(i), "echo", {"value": "x"})) for i in range(5)])
    result = run_agent("t", client=client, system="s", tools=[echo_tool([])], max_turns=3)
    assert result.stopped == "max_turns"
    assert result.turns == 3


def test_token_budget_stops_before_running_more_tools() -> None:
    calls: list[str] = []
    client = Scripted(calling(ToolCall("1", "echo", {"value": "x"}), tokens=500))
    result = run_agent(
        "t", client=client, system="s", tools=[echo_tool(calls)], max_total_tokens=100
    )
    assert result.stopped == "max_tokens_budget"
    assert calls == []
