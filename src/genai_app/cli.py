"""Command line entry point: genai ingest | ask | agent | eval."""

import argparse
import sys

from genai_app.agents.loop import run_agent
from genai_app.agents.tools import search_documents_tool
from genai_app.config import (
    EVAL_DATASETS_DIR,
    EVAL_REPORTS_DIR,
    INDEX_PATH,
    RAW_DATA_DIR,
    get_settings,
)
from genai_app.evals.runner import run_eval, save_report
from genai_app.llm import LLMError, get_client
from genai_app.prompts import load_prompt
from genai_app.rag.answer import answer_question
from genai_app.rag.index import BM25Index, build_index


def _ingest(_: argparse.Namespace) -> int:
    index = build_index(RAW_DATA_DIR)
    if not index.chunks:
        print(f"No .md or .txt files found in {RAW_DATA_DIR}", file=sys.stderr)
        return 1
    index.save(INDEX_PATH)
    print(f"Indexed {len(index.chunks)} chunks into {INDEX_PATH}")
    return 0


def _ask(args: argparse.Namespace) -> int:
    settings = get_settings()
    answer = answer_question(
        args.question,
        index=BM25Index.load(INDEX_PATH),
        client=get_client(settings),
        top_k=settings.retrieval_top_k,
    )
    print(answer.answer)
    if answer.citations:
        print("\nSources: " + ", ".join(answer.citations))
    return 0


def _agent(args: argparse.Namespace) -> int:
    settings = get_settings()
    result = run_agent(
        args.task,
        client=get_client(settings),
        system=load_prompt("research_agent").text,
        tools=[search_documents_tool(BM25Index.load(INDEX_PATH), top_k=settings.retrieval_top_k)],
        max_turns=settings.agent_max_turns,
        max_total_tokens=settings.agent_max_tokens,
    )
    print(result.text)
    print(
        f"\n[{result.stopped}: {result.turns} turns, {result.usage.total} tokens]",
        file=sys.stderr,
    )
    return 0 if result.stopped == "completed" else 1


def _eval(args: argparse.Namespace) -> int:
    settings = get_settings()
    report = run_eval(
        EVAL_DATASETS_DIR / f"{args.dataset}.jsonl",
        index=BM25Index.load(INDEX_PATH),
        client=get_client(settings),
        top_k=settings.retrieval_top_k,
    )
    for result in report.results:
        print(f"{'PASS' if result.passed else 'FAIL'}  {result.id}  {'; '.join(result.failures)}")
    path = save_report(report, EVAL_REPORTS_DIR)
    print(f"\nPass rate {report.pass_rate:.0%} ({settings.provider}). Report: {path}")
    return 0 if report.pass_rate >= args.min_pass_rate else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="genai", description=__doc__)
    commands = parser.add_subparsers(required=True)

    ingest = commands.add_parser("ingest", help="index the documents in data/raw")
    ingest.set_defaults(handler=_ingest)

    ask = commands.add_parser("ask", help="answer a question from the documents")
    ask.add_argument("question")
    ask.set_defaults(handler=_ask)

    agent = commands.add_parser("agent", help="run the research agent on a task")
    agent.add_argument("task")
    agent.set_defaults(handler=_agent)

    evaluate = commands.add_parser("eval", help="score the pipeline against a dataset")
    evaluate.add_argument("--dataset", default="smoke", help="file name in evals/datasets")
    evaluate.add_argument("--min-pass-rate", type=float, default=1.0)
    evaluate.set_defaults(handler=_eval)

    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (LLMError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
