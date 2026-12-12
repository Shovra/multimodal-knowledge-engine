import json
from pathlib import Path

from evals.schema import EvalExample
from src.ingestion.parser import compute_sha256, load_manifest, save_manifest


def test_sha256_is_deterministic(tmp_path: Path) -> None:
    sample = tmp_path / "sample.bin"
    sample.write_bytes(b"multimodal-knowledge-engine")
    assert compute_sha256(sample) == compute_sha256(sample)
    assert len(compute_sha256(sample)) == 64


def test_manifest_roundtrip(tmp_path: Path) -> None:
    manifest_file = tmp_path / "manifest.json"
    save_manifest({"doc.pdf": "abc123"}, manifest_file)
    assert load_manifest(manifest_file) == {"doc.pdf": "abc123"}


def test_golden_eval_set_is_valid() -> None:
    golden_path = Path("evals/golden_set.jsonl")
    lines = [
        line for line in golden_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    assert len(lines) >= 5
    examples = [EvalExample.model_validate(json.loads(line)) for line in lines]
    assert any(ex.must_refuse for ex in examples)
    assert any(ex.category == "table_reasoning" for ex in examples)
