"""Reproduce page ranking metrics and score snapshot Q&A outputs."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from statistics import mean, median, quantiles

from rag import ROOT, TOP_K, Index, ProviderError, answer

EVAL = ROOT / "evaluation"
DATASET = EVAL / "questions.json"
CORPUS = ROOT / "data" / "snapshot.json"


def normalize(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", value.casefold()))


def contains(text: str, phrase: str) -> bool:
    return f" {normalize(phrase)} " in f" {normalize(text)} "


def fact_coverage(text: str, groups: list[list[str]]) -> float:
    return mean(any(contains(text, phrase) for phrase in group) for group in groups)


def retrieval_scores(question: dict, hits) -> dict:
    if not question["answerable"]:
        return {}
    expected = set(question["source_urls"])
    retrieved = [hit.chunk.url for hit in hits]
    first_hit = next((rank for rank, url in enumerate(retrieved, 1) if url in expected), None)
    matched = expected.intersection(retrieved)
    return {
        "hit_at_1": int(first_hit == 1),
        "hit_at_3": int(first_hit is not None and first_hit <= 3),
        f"hit_at_{TOP_K}": int(bool(matched)),
        f"page_recall_at_{TOP_K}": len(matched) / len(expected),
        f"mrr_at_{TOP_K}": 1 / first_hit if first_hit else 0,
        f"context_fact_coverage_at_{TOP_K}": fact_coverage(
            "\n".join(hit.chunk.search_text for hit in hits), question["required"]
        ),
    }


def grade(question: dict, response: dict) -> dict:
    claimed_text = "\n".join(claim["text"] for claim in response["claims"])
    coverage = fact_coverage(claimed_text, question["required"]) if question["answerable"] else None
    evidence = {source["id"]: source for source in response["sources"]}
    cited = [source for source in evidence.values() if source["cited"]]
    expected_urls = set(question["source_urls"])
    return {
        "pass": bool(response["answered"] and coverage == 1) if question["answerable"] else not response["answered"],
        "answer_fact_coverage": coverage,
        "abstained": not response["answered"],
        "citation_urls_match": (len(expected_urls.intersection(source["url"] for source in cited))
                                / len(expected_urls)) if expected_urls else None,
        "verbatim_claim_rate": mean(any(
            normalize(claim["text"]) in normalize(evidence[source_id]["excerpt"])
            for source_id in claim["source_ids"]
        ) for claim in response["claims"]) if response["claims"] else None,
    }


def average(records: list[dict], key: str):
    values = [row[key] for row in records if row.get(key) is not None]
    return round(mean(values), 4) if values else None


def run(mode: str, limit: int | None, embeddings: bool = False) -> dict:
    index = Index(CORPUS, method="dense" if embeddings else "hybrid")
    methods = ["bm25", "hybrid", "dense", "hybrid_dense"] if embeddings else ["bm25", "hybrid"]
    questions = json.loads(DATASET.read_text(encoding="utf-8"))[:limit]
    details = []
    benchmarks = defaultdict(list)
    for question in questions:
        row = {**question, "retrieval": {}}
        for method in methods:
            hits = index.search(question["question"], TOP_K, method)
            method_scores = retrieval_scores(question, hits)
            row["retrieval"][method] = {
                **method_scores, "results": [
                    {"url": hit.chunk.url, "chunk_id": hit.chunk.id, "section": hit.chunk.section}
                    for hit in hits
                ]
            }
            if method_scores:
                benchmarks[method].append(method_scores)
        if mode != "retrieval":
            try:
                response = answer(index, question["question"], mode)
                row["response"] = {
                    "answer": response["answer"],
                    "answered": response["answered"],
                    "citations": [
                        {"id": source["id"], "url": source["url"], "section": source["section"]}
                        for source in response["sources"] if source["cited"]
                    ],
                    "latency_ms": response["latency_ms"],
                    "usage": response["usage"],
                }
                row["grade"] = grade(question, response)
            except ProviderError as error:
                row["error"] = str(error)
        details.append(row)

    scored = [row for row in details if "grade" in row]
    errors = [row for row in details if "error" in row]
    latencies = [row["response"]["latency_ms"] for row in scored]
    unanswerable = [row for row in scored if not row["answerable"]]
    answerable = [row for row in scored if row["answerable"]]
    by_category = defaultdict(list)
    for row in scored:
        by_category[row["category"]].append(row["grade"]["pass"])
    return {
        "run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": mode,
        "corpus": index.info(),
        "corpus_sha256": hashlib.sha256(CORPUS.read_bytes()).hexdigest(),
        "dataset_sha256": hashlib.sha256(DATASET.read_bytes()).hexdigest(),
        "questions": len(questions),
        "answerable": sum(q["answerable"] for q in questions),
        "unanswerable": sum(not q["answerable"] for q in questions),
        "top_k": TOP_K,
        "retrieval_summary": {
            method: {key: average(records, key) for key in records[0]} if records else {}
            for method, records in benchmarks.items()
        },
        "answer_summary": {
            "scored": len(scored),
            "errors": len(errors),
            "passes": sum(row["grade"]["pass"] for row in scored),
            "pass_rate_scored": average([row["grade"] for row in scored], "pass"),
            "pass_rate_all_attempts": round(sum(row["grade"]["pass"] for row in scored) / len(questions), 4)
            if mode != "retrieval" else None,
            "answerable_passes": sum(row["grade"]["pass"] for row in answerable),
            "answerable_scored": len(answerable),
            "answerable_fact_coverage": average([row["grade"] for row in answerable], "answer_fact_coverage"),
            "answerable_cited_gold_url_recall": average([row["grade"] for row in answerable], "citation_urls_match"),
            "abstention_passes": sum(row["grade"]["abstained"] for row in unanswerable),
            "abstention_scored": len(unanswerable),
            "verbatim_claim_rate": average([row["grade"] for row in scored], "verbatim_claim_rate"),
            "p50_ms": round(median(latencies), 1) if latencies else None,
            "p95_ms": round(quantiles(latencies, n=100, method="inclusive")[94], 1) if len(latencies) > 1 else None,
            "by_category": {category: {"passes": sum(results), "scored": len(results)}
                            for category, results in by_category.items()},
        },
        "details": details,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("offline", "retrieval", "groq"), default="offline")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--embeddings", action="store_true", help="Compare all-MiniLM-L6-v2 retrieval")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    report = run(args.mode, args.limit, args.embeddings)
    default_name = {"offline": "offline", "retrieval": "retrieval", "groq": "live-groq"}[args.mode]
    if args.embeddings:
        default_name += "-dense"
    output = args.out or EVAL / f"{default_name}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "details"}, indent=2))
    if report["answer_summary"]["errors"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
