"""The agent loop: call the model, run its tools, repeat until done or out of budget."""

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from genai_app.agents.tools import Tool, ToolInputError
from genai_app.llm.types import LLMClient, ToolCall, Usage

logger = logging.getLogger(__name__)

Approver = Callable[[ToolCall], bool]
StopReason = Literal["completed", "max_turns", "max_tokens_budget", "output_truncated"]


def deny_all(_: ToolCall) -> bool:
    return False


@dataclass
class AgentResult:
    text: str
    stopped: StopReason
    turns: int
    usage: Usage = field(default_factory=Usage)


def _run_tool(call: ToolCall, tools: dict[str, Tool], approve: Approver) -> dict[str, Any]:
    result: dict[str, Any] = {"type": "tool_result", "tool_use_id": call.id}
    tool = tools.get(call.name)
    if tool is None:
        return {**result, "content": f"Unknown tool: {call.name}", "is_error": True}
    if tool.requires_approval and not approve(call):
        return {**result, "content": "The user declined this tool call.", "is_error": True}
    try:
        return {**result, "content": tool.invoke(call.input)}
    except ToolInputError as exc:
        return {**result, "content": f"Invalid input: {exc}", "is_error": True}
    except Exception as exc:
        # Report the failure to the model so it can recover or explain.
        logger.exception("Tool %s failed", call.name)
        return {**result, "content": f"Tool failed: {type(exc).__name__}", "is_error": True}


def run_agent(
    task: str,
    *,
    client: LLMClient,
    system: str,
    tools: list[Tool],
    approve: Approver = deny_all,
    max_turns: int = 8,
    max_total_tokens: int = 200_000,
) -> AgentResult:
    by_name = {tool.name: tool for tool in tools}
    definitions = [tool.definition() for tool in tools]
    messages: list[dict[str, Any]] = [{"role": "user", "content": task}]
    usage = Usage()
    text = ""

    for turn in range(1, max_turns + 1):
        response = client.complete(system=system, messages=messages, tools=definitions)
        usage.add(response.usage)
        text = response.text or text

        # Unchanged content keeps thinking blocks valid on the next request.
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "max_tokens":
            # Tool inputs may be cut off, so nothing from this turn is safe to run.
            return AgentResult(text, "output_truncated", turn, usage)
        if response.stop_reason == "pause_turn":
            continue
        if not response.tool_calls:
            return AgentResult(text, "completed", turn, usage)
        if usage.total >= max_total_tokens:
            return AgentResult(text, "max_tokens_budget", turn, usage)

        # All results go in one message, which keeps parallel tool calls working.
        results = [_run_tool(call, by_name, approve) for call in response.tool_calls]
        messages.append({"role": "user", "content": results})

    return AgentResult(text, "max_turns", max_turns, usage)
