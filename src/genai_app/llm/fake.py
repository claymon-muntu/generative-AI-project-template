"""Deterministic offline client for tests, CI and first-run demos.

It proves the plumbing works. It says nothing about the quality of a real model.
"""

import json
import re
from html import unescape
from typing import Any

from genai_app.llm.types import LLMResponse, ToolCall, Usage
from genai_app.rag.index import tokenize

_DOCUMENT = re.compile(r'<document source="([^"]*)">\n(.*?)\n</document>', re.DOTALL)
_QUESTION = re.compile(r"<question>\n?(.*?)\n?</question>", re.DOTALL)


def _text_of(message: dict[str, Any]) -> str:
    content = message["content"]
    if isinstance(content, str):
        return content
    parts = []
    for block in content:
        if block.get("type") == "text":
            parts.append(block["text"])
        elif block.get("type") == "tool_result":
            parts.append(str(block["content"]))
    return "\n".join(parts)


def _best_sentence(question: str, text: str) -> str:
    wanted = set(tokenize(question))
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return max(sentences, key=lambda sentence: len(wanted & set(tokenize(sentence))))


def _best_document(question: str, text: str) -> tuple[str, str]:
    """Return the source and best sentence across every document in the text."""
    wanted = set(tokenize(question))
    candidates = [
        (source, _best_sentence(question, unescape(body)))
        for source, body in _DOCUMENT.findall(text)
    ]
    if not candidates:
        return "", ""
    return max(candidates, key=lambda pair: len(wanted & set(tokenize(pair[1]))))


class FakeLLMClient:
    def complete(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        output_schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        last = _text_of(messages[-1])
        usage = Usage(input_tokens=len(last) // 4, output_tokens=20)

        if output_schema is not None:
            match = _QUESTION.search(last)
            question = match.group(1) if match else last
            source, sentence = _best_document(question, last)
            answer = {
                "answer": sentence or "The documents do not cover this.",
                "citations": [source] if source else [],
                "answerable": bool(source),
            }
            return self._reply(json.dumps(answer), usage)

        already_called = any(
            isinstance(m["content"], list)
            and any(block.get("type") == "tool_result" for block in m["content"])
            for m in messages
        )
        if tools and not already_called:
            call = ToolCall(id="fake_tool_1", name=tools[0]["name"], input={"query": last})
            content = [{"type": "tool_use", "id": call.id, "name": call.name, "input": call.input}]
            return LLMResponse(
                text="",
                stop_reason="tool_use",
                model="fake",
                usage=usage,
                tool_calls=[call],
                content=content,
            )

        question = _text_of(messages[0])
        _, sentence = _best_document(question, last)
        return self._reply(sentence or last, usage)

    @staticmethod
    def _reply(text: str, usage: Usage) -> LLMResponse:
        return LLMResponse(
            text=text,
            stop_reason="end_turn",
            model="fake",
            usage=usage,
            content=[{"type": "text", "text": text}],
        )
