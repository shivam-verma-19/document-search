"""Offline lexical RAG retrieval benchmark; no network or provider credentials needed."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path


DATASET = Path(__file__).with_name("rag_benchmark.json")


def tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def rank_documents(query: str, documents: list[dict]) -> list[str]:
    query_tokens = tokenize(query)
    ranked = []
    for document in documents:
        document_tokens = tokenize(document["text"])
        overlap = len(query_tokens & document_tokens)
        ranked.append((overlap / max(1, len(query_tokens)), document["id"]))
    return [
        document_id
        for _, document_id in sorted(ranked, key=lambda item: item[0], reverse=True)
    ]


def run_benchmark(dataset_path: Path = DATASET) -> dict:
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    recalls = []
    reciprocal_ranks = []

    for case in dataset["cases"]:
        ranking = rank_documents(case["query"], dataset["documents"])[:2]
        relevant = set(case["relevant_document_ids"])
        recalls.append(len(relevant.intersection(ranking)) / len(relevant))
        reciprocal_ranks.append(
            next(
                (
                    1.0 / (index + 1)
                    for index, document_id in enumerate(ranking)
                    if document_id in relevant
                ),
                0.0,
            )
        )

    metrics = {
        "recall_at_2": sum(recalls) / len(recalls),
        "mrr_at_2": sum(reciprocal_ranks) / len(reciprocal_ranks),
    }
    thresholds = dataset["thresholds"]
    failures = {
        name: (value, thresholds[name])
        for name, value in metrics.items()
        if value < thresholds[name]
    }
    return {"metrics": metrics, "thresholds": thresholds, "failures": failures}


if __name__ == "__main__":
    report = run_benchmark()
    print(json.dumps(report, indent=2))
    sys.exit(1 if report["failures"] else 0)
