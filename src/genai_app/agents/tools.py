"""Tool definitions. Inputs are validated with Pydantic before a tool ever runs."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from genai_app.guardrails import wrap_untrusted
from genai_app.rag.index import BM25Index


class ToolInputError(Exception):
    """The model sent input that does not match the tool's schema."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_model: type[BaseModel]
    run: Callable[[Any], str]
    # Set this on anything that changes state, spends money or contacts people.
    requires_approval: bool = False

    def definition(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_model.model_json_schema(),
        }

    def invoke(self, raw_input: dict[str, Any]) -> str:
        try:
            parsed = self.input_model.model_validate(raw_input)
        except ValidationError as exc:
            raise ToolInputError(str(exc)) from exc
        return self.run(parsed)


class SearchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(description="Keywords to search for.")


def search_documents_tool(index: BM25Index, *, top_k: int = 4) -> Tool:
    def run(parsed: SearchInput) -> str:
        results = index.search(parsed.query, k=top_k)
        if not results:
            return json.dumps({"results": [], "note": "No matches. Try different keywords."})
        return "\n\n".join(
            wrap_untrusted(result.chunk.text, source=result.chunk.source) for result in results
        )

    return Tool(
        name="search_documents",
        description=(
            "Search the project's document collection by keyword and return the best passages "
            "with their source. Use it to find facts before answering."
        ),
        input_model=SearchInput,
        run=run,
    )
