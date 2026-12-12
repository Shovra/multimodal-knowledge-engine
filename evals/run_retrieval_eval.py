from __future__ import annotations

import json
import re
from pathlib import Path

from evals.schema import EvalExample
from src.ingestion.models import ParsedDocument
from src.retrieval.chunker import (
    naive_chunk_document,
    structure_aware_chunk_document,
)
from src.retrieval.index import HybridRetriever, SearchMode

PROCESSED_DIR = Path("data/processed")
GOLDEN_PATH = Path("evals/golden_set.jsonl")


def load_documents(processed_dir: Path = PROCESSED_DIR) -> list[ParsedDocument]:
    docs: list[ParsedDocument] = []
    for path in sorted(processed_dir.glob("*.json")):
        if path.name == "manifest.json":
            continue
        raw = path.read_text(encoding="utf-8")
        docs.append(ParsedDocument.model_validate_json(raw))
    return docs


def load_golden_set(path: Path = GOLDEN_PATH) -> list[EvalExample]:
    lines = [
        line
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return [EvalExample.model_validate(json.loads(line)) for line in lines]


def extract_numeric_facts(answer: str | None) -> list[str]:
    if not answer:
        return []
    raw_nums = re.findall(r"\d[\d,\.]*", answer)
    return [num.replace(",", "") for num in raw_nums]


def is_evidence_hit(chunk_doc_id: str, chunk_text: str, ex: EvalExample) -> bool:
    if chunk_doc_id not in ex.expected_doc_ids:
        return False
    facts = extract_numeric_facts(ex.expected_answer)
    if not facts:
        return True
    normalized_text = chunk_text.replace(",", "")
    return any(fact in normalized_text for fact in facts)


def compute_mrr(ranks: list[int | None]) -> float:
    if not ranks:
        return 0.0
    return sum(1.0 / r for r in ranks if r is not None) / len(ranks)


def evaluate_config(
    retriever: HybridRetriever,
    collection_name: str,
    mode: SearchMode,
    examples: list[EvalExample],
    top_k: int = 5,
) -> dict[str, float]:
    answerable = [ex for ex in examples if not ex.must_refuse]
    unanswerable = [ex for ex in examples if ex.must_refuse]

    doc_hits = 0
    evidence_hits = 0
    first_ranks: list[int | None] = []

    for ex in answerable:
        points = retriever.search(collection_name, ex.question, mode=mode, top_k=top_k)
        retrieved_docs = [str(p.payload.get("doc_id", "")) for p in points if p.payload]
        if any(doc_id in ex.expected_doc_ids for doc_id in retrieved_docs):
            doc_hits += 1

        hit_rank: int | None = None
        for rank, point in enumerate(points, start=1):
            payload = point.payload or {}
            if is_evidence_hit(
                str(payload.get("doc_id", "")),
                str(payload.get("text", "")),
                ex,
            ):
                hit_rank = rank
                break

        if hit_rank is not None:
            evidence_hits += 1
        first_ranks.append(hit_rank)

    trap_scores: list[float] = []
    for ex in unanswerable:
        points = retriever.search(collection_name, ex.question, mode=mode, top_k=1)
        if points:
            trap_scores.append(float(points[0].score))

    n = max(len(answerable), 1)
    return {
        "doc_recall_at_5": doc_hits / n,
        "evidence_recall_at_5": evidence_hits / n,
        "mrr_at_5": compute_mrr(first_ranks),
        "trap_top1_score": sum(trap_scores) / max(len(trap_scores), 1),
    }


def main() -> None:
    docs = load_documents()
    if not docs:
        msg = "No parsed documents found. Run: python -m src.ingestion.parser"
        raise RuntimeError(msg)

    examples = load_golden_set()
    naive_chunks = [c for doc in docs for c in naive_chunk_document(doc)]
    structured_chunks = [c for doc in docs for c in structure_aware_chunk_document(doc)]

    retriever = HybridRetriever()
    try:
        print(f"Indexing {len(naive_chunks)} naive chunks...")
        retriever.build_collection("naive_chunks", naive_chunks)
        print(f"Indexing {len(structured_chunks)} structure-aware chunks...")
        retriever.build_collection("structured_chunks", structured_chunks)

        configs: list[tuple[str, str, SearchMode]] = [
            ("Naive + Dense", "naive_chunks", "dense"),
            ("Structured + Dense", "structured_chunks", "dense"),
            ("Structured + Hybrid (RRF)", "structured_chunks", "hybrid"),
        ]

        header = "| Pipeline Config | Doc Recall@5 | Evidence Recall@5 | MRR@5 | Trap Top-1 |"
        print(f"\n{header}")
        print("| :--- | ---: | ---: | ---: | ---: |")
        for label, collection, mode in configs:
            metrics = evaluate_config(retriever, collection, mode, examples, top_k=5)
            print(
                f"| {label} | {metrics['doc_recall_at_5']:.2f} | "
                f"{metrics['evidence_recall_at_5']:.2f} | "
                f"{metrics['mrr_at_5']:.2f} | {metrics['trap_top1_score']:.3f} |"
            )
    finally:
        retriever.close()


if __name__ == "__main__":
    main()
