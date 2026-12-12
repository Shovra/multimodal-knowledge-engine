from __future__ import annotations

import hashlib
import json
from pathlib import Path

from docling.document_converter import DocumentConverter

from src.ingestion.models import ExtractedTable, ParsedDocument

RAW_DIR = Path("data/raw_pdfs")
PROCESSED_DIR = Path("data/processed")
MANIFEST_PATH = PROCESSED_DIR / "manifest.json"


def compute_sha256(file_path: Path) -> str:
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_manifest(path: Path = MANIFEST_PATH) -> dict[str, str]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_manifest(manifest: dict[str, str], path: Path = MANIFEST_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")


def parse_pdf(pdf_path: Path, converter: DocumentConverter) -> ParsedDocument:
    file_hash = compute_sha256(pdf_path)
    result = converter.convert(pdf_path)
    doc = result.document

    tables: list[ExtractedTable] = []
    for idx, table in enumerate(doc.tables):
        pages = sorted({prov.page_no for prov in table.prov})
        frame = table.export_to_dataframe(doc=doc)
        tables.append(
            ExtractedTable(
                table_id=f"{pdf_path.stem}_table_{idx}",
                page_numbers=pages,
                markdown=table.export_to_markdown(doc=doc),
                num_rows=int(frame.shape[0]),
                num_cols=int(frame.shape[1]),
            )
        )

    return ParsedDocument(
        doc_id=pdf_path.stem,
        filename=pdf_path.name,
        sha256=file_hash,
        num_pages=len(doc.pages),
        markdown=doc.export_to_markdown(),
        tables=tables,
    )


def ingest_directory(
    raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
    manifest_path: Path = MANIFEST_PATH,
) -> list[Path]:
    processed_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(manifest_path)
    pdf_files = sorted(raw_dir.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDF files found in {raw_dir}")
        return []

    converter: DocumentConverter | None = None
    written_files: list[Path] = []

    for pdf_path in pdf_files:
        file_hash = compute_sha256(pdf_path)
        out_path = processed_dir / f"{pdf_path.stem}.json"

        if manifest.get(pdf_path.name) == file_hash and out_path.exists():
            print(f"[SKIP] {pdf_path.name} (unchanged)")
            continue

        if converter is None:
            converter = DocumentConverter()

        print(f"[PARSE] {pdf_path.name}...")
        parsed = parse_pdf(pdf_path, converter)
        out_path.write_text(parsed.model_dump_json(indent=2), encoding="utf-8")
        manifest[pdf_path.name] = file_hash
        save_manifest(manifest, manifest_path)
        written_files.append(out_path)
        print(
            f"[DONE] {pdf_path.name}: {parsed.num_pages} pages, "
            f"{len(parsed.tables)} tables -> {out_path}"
        )

    return written_files


if __name__ == "__main__":
    ingest_directory()
