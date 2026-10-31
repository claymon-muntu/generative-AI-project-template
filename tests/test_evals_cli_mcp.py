import asyncio
from pathlib import Path

import pytest

from genai_app import cli, config
from genai_app.evals.runner import EvalCase, run_eval, score
from genai_app.llm.fake import FakeLLMClient
from genai_app.rag.answer import Answer
from genai_app.rag.index import build_index


def test_smoke_dataset_passes_offline() -> None:
    report = run_eval(
        config.EVAL_DATASETS_DIR / "smoke.jsonl",
        index=build_index(config.RAW_DATA_DIR),
        client=FakeLLMClient(),
        top_k=4,
    )
    assert [r.id for r in report.results if not r.passed] == []


def test_score_reports_each_failed_check() -> None:
    case = EvalCase(id="c", question="q", must_include=["x"], must_not_include=["bad"])
    answer = Answer(answer="a bad reply", citations=[], answerable=False)
    assert len(score(case, answer)) == 4


def test_cli_runs_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("GENAI_PROVIDER", "fake")
    monkeypatch.setattr(cli, "INDEX_PATH", tmp_path / "index.json")
    monkeypatch.setattr(cli, "EVAL_REPORTS_DIR", tmp_path / "reports")

    assert cli.main(["ingest"]) == 0
    assert cli.main(["ask", "How long does express shipping take?"]) == 0
    assert "two business days" in capsys.readouterr().out
    assert cli.main(["agent", "How long does express shipping take?"]) == 0
    assert cli.main(["eval"]) == 0
    assert list((tmp_path / "reports").glob("smoke-*.json"))


def test_cli_explains_a_missing_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("GENAI_PROVIDER", "fake")
    monkeypatch.setattr(cli, "INDEX_PATH", tmp_path / "missing.json")
    assert cli.main(["ask", "anything"]) == 1
    assert "genai ingest" in capsys.readouterr().err


def test_cli_explains_missing_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("ANTHROPIC_CONFIG_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("GENAI_PROVIDER", "anthropic")
    monkeypatch.setattr(cli, "INDEX_PATH", tmp_path / "index.json")
    assert cli.main(["ingest"]) == 0
    assert cli.main(["ask", "How long does express shipping take?"]) == 1
    assert "No Anthropic credentials" in capsys.readouterr().err


def test_mcp_server_exposes_search() -> None:
    pytest.importorskip("mcp")
    from genai_app.mcp_server import mcp

    names = [tool.name for tool in asyncio.run(mcp.list_tools())]
    assert names == ["search_documents"]
