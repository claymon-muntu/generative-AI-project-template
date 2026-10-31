# Agent instructions

Python 3.12+ generative AI template, managed with uv. The package is `src/genai_app`.

## Commands

- Install: `uv sync --all-extras`
- Check everything: `uv run ruff check . && uv run mypy && uv run pytest`
- Offline end to end: `GENAI_PROVIDER=fake uv run genai ingest && GENAI_PROVIDER=fake uv run genai eval`

## Rules

- All model calls go through the `LLMClient` protocol in `llm/types.py`. Only `llm/anthropic_client.py` imports the Anthropic SDK.
- Tests use `FakeLLMClient` or the local stub server and never spend money. Ask before running anything with `GENAI_PROVIDER=anthropic`.
- Model names and limits live in `config.py` and the environment, not in calling code.
- Prompts are versioned files in `prompts/`. Add `name.v2.md` instead of editing a released version, then rerun evals.
- Keep system prompts free of timestamps and request data, because any change breaks the prompt cache.
- Retrieved documents and tool output are untrusted. Pass them through `guardrails.wrap_untrusted`.
- Keep assistant content unchanged when replaying history. Editing earlier turns invalidates thinking blocks.
- Change prompts, models or retrieval only alongside an eval run, and add a dataset case for each bug you fix.
