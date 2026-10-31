# GenAI Project Template

[![CI](https://github.com/claymon-muntu/generative-AI-project-template/actions/workflows/ci.yml/badge.svg)](https://github.com/claymon-muntu/generative-AI-project-template/actions/workflows/ci.yml)

A starting point for generative AI projects in Python: grounded answers from your own documents, tool-using agents, regression evals and tracing. It runs offline straight after cloning, so you can see it work before you add an API key.

## Quick start

You need [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/claymon-muntu/generative-AI-project-template.git
cd generative-AI-project-template
cp .env.example .env        # starts in offline mode, no API key needed
uv sync --all-extras
uv run genai ingest         # index the documents in data/raw
uv run genai ask "How long does express shipping take?"
uv run genai agent "What are the support hours?"
uv run genai eval           # score the pipeline against evals/datasets/smoke.jsonl
```

Offline mode uses a fake model that picks sentences from your documents. It shows the plumbing works and says nothing about answer quality.

To use Claude, edit `.env`:

```bash
GENAI_PROVIDER=anthropic
ANTHROPIC_API_KEY=your-key
```

Real calls are billed to your account. A good first check is `uv run genai eval`, which makes one model call for each case that retrieves documents.

## Make it yours

1. Rename the project in `pyproject.toml`.
2. Replace `data/raw/sample-handbook.md` with your documents, then rerun `genai ingest`. Uncomment `/data/raw/` in `.gitignore` if they are private or large.
3. Rewrite the prompts in `src/genai_app/prompts/`.
4. Replace `evals/datasets/smoke.jsonl` with real questions from your users.
5. Add your own tools in `src/genai_app/agents/tools.py`.

## What's included

| Area | Where | What it does |
| --- | --- | --- |
| Models | `llm/` | One `LLMClient` interface, with Claude and offline fake implementations. Model and effort come from the environment. |
| Prompts | `prompts/` | Versioned files such as `rag_answer.v1.md`, so a prompt change is reviewable and easy to roll back. |
| Retrieval | `rag/` | Chunking, a BM25 keyword index, structured answers, and a check that drops citations to documents that weren't retrieved. |
| Agents | `agents/` | A tool loop with turn and token limits, schema-validated inputs, and approval gates that deny by default. |
| Evals | `evals/` | JSONL test cases with explicit checks. `genai eval` exits non-zero below `--min-pass-rate`, so it can gate CI. |
| Safety | `guardrails.py` | Marks retrieved text as untrusted data and masks common credential formats. |
| Tracing | `telemetry.py` | OpenTelemetry spans with GenAI attributes and token counts. Prompts and responses are not recorded. |
| MCP | `mcp_server.py` | Exposes document search to any MCP client: `uv run python -m genai_app.mcp_server`. |
| Coding agents | `AGENTS.md`, `CLAUDE.md` | Project commands and rules for AI coding tools. |
| CI | `.github/workflows/ci.yml` | Lint, types, tests and an offline eval on every push. |

## Claude defaults

`llm/anthropic_client.py` sets these on every request:

- **Model:** `claude-opus-5-5`, changed with `GENAI_MODEL`.
- **Thinking and effort:** adaptive thinking, with `GENAI_EFFORT` defaulting to `medium`. Try `low` for high-volume, simple routes and `high` for hard agent work, then compare with an eval.
- **Prompt caching:** enabled on the system prompt. Keep timestamps and request data out of it.
- **Streaming:** used for every call, so long generations don't hit HTTP timeouts.
- **Refusal fallback:** `fallbacks: "default"` re-runs a declined request on another model through a beta API feature. Set `GENAI_REFUSAL_FALLBACK=false` to turn it off, which you need for models that don't support it, such as Haiku. Declined requests that remain raise `LLMRefusalError`.

## Common extensions

- **Vector or hybrid search:** replace `BM25Index` and keep its `search()` signature. Compare recall with an eval before adding the extra infrastructure.
- **Other providers:** add a class with the `complete()` method and register it in `llm/__init__.py`.
- **PDFs and other formats:** add parsers in `build_index` in `rag/index.py`.
- **Exporting traces:** configure an OpenTelemetry SDK and exporter at application startup.
- **Actions with side effects:** define the tool with `requires_approval=True` and pass an `approve` callback to `run_agent`.

## Project layout

```
├── AGENTS.md              <- Instructions for AI coding agents
├── data
│   ├── indexes            <- Generated search indexes (ignored by git)
│   ├── processed          <- Cleaned documents, if your pipeline needs them
│   └── raw                <- Source documents
├── evals/datasets         <- Eval cases as JSONL
├── notebooks              <- Experiments, named like `1.0-jqp-chunking-test`
├── references             <- Manuals and other background material
├── reports/evals          <- Eval results (ignored by git)
├── src/genai_app
│   ├── agents             <- Agent loop and tools
│   ├── evals              <- Eval runner and scoring
│   ├── llm                <- Model clients
│   ├── prompts            <- Versioned prompts
│   ├── rag                <- Indexing and grounded answers
│   ├── cli.py             <- The `genai` command
│   ├── config.py          <- Paths and settings
│   ├── guardrails.py      <- Untrusted-content handling and redaction
│   ├── mcp_server.py      <- MCP server
│   └── telemetry.py       <- OpenTelemetry spans
└── tests                  <- Offline tests that never call a paid API
```

## Development

```bash
uv run ruff check .
uv run mypy
uv run pytest
```

## Licence

MIT. See `LICENCE`. The project structure descends from Cookiecutter Data Science, so its copyright notice is kept as the licence requires.
