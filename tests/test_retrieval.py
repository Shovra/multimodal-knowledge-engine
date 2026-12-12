from evals.run_retrieval_eval import compute_mrr, extract_numeric_facts
from src.ingestion.models import ExtractedTable, ParsedDocument
from src.retrieval.chunker import (
    naive_chunk_document,
    structure_aware_chunk_document,
)


def _sample_doc() -> ParsedDocument:
    return ParsedDocument(
        doc_id="sample_paper",
        filename="sample_paper.pdf",
        sha256="a" * 64,
        num_pages=2,
        markdown=(
            "# Intro\n\nTransformer uses 4000 warmup steps.\n\n"
            "| Model | BLEU |\n| --- | --- |\n| Big | 28.4 |\n\n"
            "# Results\n\nBig model trained for 3.5 days."
        ),
        tables=[
            ExtractedTable(
                table_id="sample_paper_table_0",
                page_numbers=[2],
                markdown="| Model | BLEU |\n| --- | --- |\n| Big | 28.4 |",
                num_rows=1,
                num_cols=2,
            )
        ],
    )


def test_structure_aware_keeps_tables_intact() -> None:
    doc = _sample_doc()
    chunks = structure_aware_chunk_document(doc)
    table_chunks = [c for c in chunks if c.chunk_type == "table"]
    assert len(table_chunks) == 1
    assert "28.4" in table_chunks[0].text
    assert table_chunks[0].page_numbers == [2]


def test_naive_chunk_ids_are_deterministic() -> None:
    doc = _sample_doc()
    first = [c.chunk_id for c in naive_chunk_document(doc, chunk_size=50, overlap=10)]
    second = [c.chunk_id for c in naive_chunk_document(doc, chunk_size=50, overlap=10)]
    assert first == second
    assert len(first) >= 2


def test_metrics_helpers() -> None:
    assert extract_numeric_facts("80,863 pages and 28.4 BLEU") == ["80863", "28.4"]
    assert compute_mrr([1, 2, None]) == 0.5
