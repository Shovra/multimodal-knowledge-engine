from __future__ import annotations

from pathlib import Path

from src.ingestion.models import ParsedDocument
from src.ingestion.parser import PROCESSED_DIR, RAW_DIR, ingest_directory
from src.retrieval.chunker import structure_aware_chunk_document
from src.retrieval.index import HybridRetriever


def load_processed_documents(
    processed_dir: Path = PROCESSED_DIR,
) -> list[ParsedDocument]:
    docs: list[ParsedDocument] = []
    for path in sorted(processed_dir.glob("*.json")):
        if path.name == "manifest.json":
            continue
        raw = path.read_text(encoding="utf-8")
        docs.append(ParsedDocument.model_validate_json(raw))
    return docs


def run_indexing_pipeline(
    raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
    collection_name: str = "structured_chunks",
) -> int:
    ingest_directory(raw_dir=raw_dir, processed_dir=processed_dir)
    docs = load_processed_documents(processed_dir=processed_dir)
    if not docs:
        print(f"No processed documents found in {processed_dir}")
        return 0

    chunks = [c for doc in docs for c in structure_aware_chunk_document(doc)]
    retriever = HybridRetriever()
    try:
        count = retriever.build_collection(collection_name, chunks)
        print(f"[INDEXED] {count} structure-aware chunks -> '{collection_name}'")
        return count
    finally:
        retriever.close()


if __name__ == "__main__":
    run_indexing_pipeline()
