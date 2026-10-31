"""Grounded question answering: retrieve, generate structured output, check citations."""

import logging

from pydantic import BaseModel, ConfigDict, ValidationError

from genai_app.guardrails import redact_secrets, wrap_untrusted
from genai_app.llm.types import LLMClient, LLMError
from genai_app.prompts import load_prompt
from genai_app.rag.index import BM25Index

logger = logging.getLogger(__name__)


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str
    citations: list[str]
    answerable: bool


def answer_question(
    question: str, *, index: BM25Index, client: LLMClient, top_k: int = 4
) -> Answer:
    results = index.search(question, k=top_k)
    if not results:
        # Nothing to ground an answer in, so skip the model call and its cost.
        return Answer(
            answer="The indexed documents do not cover this.", citations=[], answerable=False
        )

    documents = "\n\n".join(
        wrap_untrusted(result.chunk.text, source=result.chunk.source) for result in results
    )
    response = client.complete(
        system=load_prompt("rag_answer").text,
        messages=[
            {
                "role": "user",
                "content": f"{documents}\n\n<question>\n{redact_secrets(question)}\n</question>",
            }
        ],
        output_schema=Answer.model_json_schema(),
    )

    if response.stop_reason == "max_tokens":
        raise LLMError("The response hit GENAI_MAX_TOKENS before finishing.")
    try:
        answer = Answer.model_validate_json(response.text)
    except ValidationError as exc:
        raise LLMError("The model did not return a valid answer.") from exc

    # Models can invent sources, so keep only citations that were really retrieved.
    retrieved = {result.chunk.source for result in results}
    unknown = [citation for citation in answer.citations if citation not in retrieved]
    if unknown:
        logger.warning("Dropped citations that were not retrieved: %s", unknown)
    answer.citations = [citation for citation in answer.citations if citation in retrieved]
    return answer
