"""Run a JSONL dataset through the RAG pipeline and score each case with explicit checks."""

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from genai_app.llm.types import LLMClient, LLMError
from genai_app.rag.answer import Answer, answer_question
from genai_app.rag.index import BM25Index


class EvalCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    question: str
    must_include: list[str] = []
    must_not_include: list[str] = []
    expect_answerable: bool = True


@dataclass
class CaseResult:
    id: str
    passed: bool
    failures: list[str]
    answer: str


@dataclass
class EvalReport:
    dataset: str
    pass_rate: float
    results: list[CaseResult]


def score(case: EvalCase, answer: Answer) -> list[str]:
    """Return the checks that failed. An empty list means the case passed."""
    failures = []
    text = answer.answer.lower()
    if answer.answerable != case.expect_answerable:
        failures.append(f"expected answerable={case.expect_answerable}")
    if case.expect_answerable and not answer.citations:
        failures.append("no valid citation")
    failures += [f"missing {term!r}" for term in case.must_include if term.lower() not in text]
    failures += [f"contains {term!r}" for term in case.must_not_include if term.lower() in text]
    return failures


def run_eval(dataset_path: Path, *, index: BM25Index, client: LLMClient, top_k: int) -> EvalReport:
    lines = dataset_path.read_text(encoding="utf-8").splitlines()
    cases = [EvalCase.model_validate_json(line) for line in lines if line.strip()]
    if not cases:
        raise ValueError(f"{dataset_path} has no eval cases")

    results = []
    for case in cases:
        try:
            answer = answer_question(case.question, index=index, client=client, top_k=top_k)
        except LLMError as exc:
            # One failed call counts against the score and the run continues.
            results.append(CaseResult(case.id, False, [str(exc)], ""))
            continue
        failures = score(case, answer)
        results.append(CaseResult(case.id, not failures, failures, answer.answer))

    pass_rate = sum(result.passed for result in results) / len(results)
    return EvalReport(dataset_path.stem, pass_rate, results)


def save_report(report: EvalReport, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = directory / f"{report.dataset}-{stamp}.json"
    path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    return path
