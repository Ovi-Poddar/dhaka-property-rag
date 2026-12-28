"""Compare retrieval and end-to-end extractive results on labeled questions."""

import argparse
import json
from math import ceil
from pathlib import Path
from statistics import mean

from .config import state_directory
from .embeddings import EMBEDDING_MODELS
from .sources import DATA_DIR, read_jsonl
from .text import BENGALI
from .workflow import Assistant


def evaluate(assistant, cases, mode):
    rows = []
    for case in cases:
        response = assistant.ask(case["q"], mode, trace_path=None)
        required_sources = set(case.get("sources") or ([case["file"]] if "file" in case else []))
        answerable = bool(required_sources)
        citations = response["citations"]
        trace = response["trace"]
        candidates = trace["result_sources"]
        def relevant(citation):
            return citation["file"] in required_sources and (
                "section" not in case or citation["section"] == case["section"]
            )

        first = next((rank for rank, citation in enumerate(candidates, 1) if relevant(citation)), None)
        retrieved = {citation["file"] for citation in candidates if relevant(citation)}
        cited = {citation["file"] for citation in citations if relevant(citation)}
        expected = case.get("expect", [])
        rows.append({
            **{key: case[key] for key in ("id", "workflow", "review_note") if key in case},
            "question": case["q"], "answerable": answerable, "rank": first,
            "expected_sources": sorted(required_sources),
            "relevant_retrieved_sources": sorted(retrieved),
            "citation_hit": answerable and required_sources <= cited,
            "cited_sources": [citation["file"] for citation in citations],
            "language": "bn" if BENGALI.search(case["q"]) else "en", "decision": trace["decision"],
            "embedding_query_tokens": trace.get("embedding_query_tokens"),
            "embedding_index_tokens": trace.get("embedding_index_tokens"), "answer_usage": trace["usage"],
            "fact_match": all(fact.casefold() in response["answer"].casefold() for fact in expected)
            if expected else None,
            "abstained": not citations, "total_ms": trace["total_ms"],
        })
    positives = [row for row in rows if row["answerable"]]
    negatives = [row for row in rows if not row["answerable"]]
    facts = [row for row in positives if row["fact_match"] is not None]
    latencies = sorted(row["total_ms"] for row in rows)
    metrics = {
        "hit_at_5": mean(row["rank"] is not None for row in positives),
        "mrr_at_5": mean(1 / row["rank"] if row["rank"] else 0 for row in positives),
        "complete_retrieval_at_5": mean(row["expected_sources"] == row["relevant_retrieved_sources"]
                                        for row in positives),
        "citation_hit_rate": mean(row["citation_hit"] for row in positives),
        "fact_and_citation_match_rate": mean(row["fact_match"] and row["citation_hit"] for row in facts),
        "unanswerable_abstention_rate": mean(row["abstained"] for row in negatives),
        "p95_total_ms": latencies[ceil(len(rows) * 0.95) - 1],
    }
    return {"metrics": {key: round(value, 3) for key, value in metrics.items()}, "cases": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("development", "challenge", "scenarios"), default="development")
    parser.add_argument("--mode", choices=("bm25", "dense", "hybrid", "reranked"), action="append")
    providers = parser.add_mutually_exclusive_group()
    providers.add_argument("--model", help="Evaluate a locally installed Ollama model instead of excerpts")
    providers.add_argument("--openai-model", help="Evaluate an OpenAI model using your API key")
    parser.add_argument("--embedding-model", choices=EMBEDDING_MODELS)
    parser.add_argument("--output", type=Path, help="Write the completed report to a file")
    parser.add_argument("--check", action="store_true", help="Exit with an error if any labeled check fails")
    args = parser.parse_args()
    try:
        assistant = Assistant(vector_directory=state_directory() / ".embedding-cache",
                              model=args.model, openai_model=args.openai_model, embedding_model=args.embedding_model)
    except ValueError as error:
        parser.error(str(error))
    case_path = DATA_DIR / "evals" / {
        "development": "core-eval.jsonl",
        "challenge": "core-challenge.jsonl",
        "scenarios": "scenarios.jsonl",
    }[args.split]
    cases = read_jsonl(case_path)
    modes = args.mode or assistant.modes
    if any(mode not in assistant.modes for mode in modes):
        parser.error("That retrieval mode is unavailable for this corpus.")
    results = {mode: evaluate(assistant, cases, mode) for mode in modes}
    report = json.dumps({"revision": assistant.manifest["revision"], "chunks": len(assistant.chunks),
                         "answer_policy": assistant.manifest.get("answer_policy"),
                         "answer_mode": assistant.answer_mode, "model": assistant.model, "split": args.split,
                         "embedding_model": assistant.embedding_model, "vector_store": assistant.vector_store,
                         "results": results}, indent=2)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
    else:
        print(report)
    if args.check and any(
        not (row["citation_hit"] and row["fact_match"] is not False
             if row["answerable"] else row["abstained"])
        for result in results.values() for row in result["cases"]
    ):
        parser.exit(1, "At least one evaluation check failed.\n")


if __name__ == "__main__":
    main()
