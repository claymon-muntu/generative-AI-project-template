"""Expose document search to MCP clients. Install with `uv sync --extra mcp`.

Run it over stdio with `uv run python -m genai_app.mcp_server`.
"""

from mcp.server.mcpserver import MCPServer

from genai_app.config import INDEX_PATH, get_settings
from genai_app.guardrails import wrap_untrusted
from genai_app.rag.index import BM25Index

mcp = MCPServer("genai-project-template")


@mcp.tool()
def search_documents(query: str) -> str:
    """Search the project's document collection by keyword. Returns passages with sources."""
    results = BM25Index.load(INDEX_PATH).search(query, k=get_settings().retrieval_top_k)
    if not results:
        return "No matches. Try different keywords."
    return "\n\n".join(wrap_untrusted(r.chunk.text, source=r.chunk.source) for r in results)


if __name__ == "__main__":
    mcp.run()
