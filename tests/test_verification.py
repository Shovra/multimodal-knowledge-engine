from src.ingestion.models import ParsedDocument
from src.retrieval.chunker import extract_doc_context
from src.retrieval.reranker import RankedCandidate, should_refuse
from src.verification.nli import (
    ClaimVerifier,
    extract_evidence_spans,
    normalize_for_nli,
    split_claims,
)


def _candidate(doc_id: str, text: str, logit: float) -> RankedCandidate:
    return RankedCandidate(
        chunk_id=f"{doc_id}_0",
        doc_id=doc_id,
        chunk_type="text",
        section_title="Results",
        page_numbers=[1],
        text=text,
        retrieval_score=0.75,
        rerank_logit=logit,
        rerank_prob=0.9,
    )


def test_normalize_for_nli_cleans_comments_escapes_and_commas() -> None:
    raw = r"DocLayNet has 80,863 pages. <!-- image --> We used warmup\_steps = 4000."
    cleaned = normalize_for_nli(raw)
    assert "<!--" not in cleaned
    assert "80863" in cleaned
    assert "warmup steps = 4000" in cleaned


def test_extract_doc_context_captures_title_and_abstract() -> None:
    doc = ParsedDocument(
        doc_id="attention_2017",
        filename="attention_2017.pdf",
        sha256="b" * 64,
        num_pages=15,
        markdown=(
            "## Attention Is All You Need\n\n"
            "## Abstract\n\n"
            "We propose a new simple network architecture, the Transformer.\n\n"
            "## 1 Introduction\n\nBody text here."
        ),
    )
    ctx = extract_doc_context(doc)
    assert "Attention Is All You Need" in ctx
    assert "Transformer" in ctx


def test_split_claims_preserves_decimals() -> None:
    text = "Transformer big achieved 28.4 BLEU. Training took 3.5 days."
    claims = split_claims(text)
    assert len(claims) == 2
    assert "28.4" in claims[0]
    assert "3.5" in claims[1]


def test_extract_evidence_spans_linearizes_tables_and_windows() -> None:
    chunk = (
        "DocLayNet provides 80,863 unique pages. It spans six categories.\n"
        "| Model | BLEU |\n| --- | --- |\n| Transformer Big | 28.4 |"
    )
    spans = extract_evidence_spans(chunk)
    assert any("80863 unique pages" in s for s in spans)
    assert any("Model: Transformer Big; BLEU: 28.4" in s for s in spans)


def test_refusal_gating_threshold() -> None:
    strong = [_candidate("doc1", "Relevant text", logit=3.2)]
    weak = [_candidate("doc1", "Unrelated text", logit=-6.4)]
    assert should_refuse([], min_logit=0.0) is True
    assert should_refuse(strong, min_logit=0.0) is False
    assert should_refuse(weak, min_logit=0.0) is True


def test_claim_verifier_classifies_statuses() -> None:
    def fake_scorer(pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        out: list[dict[str, float]] = []
        for _, claim in pairs:
            if "4000" in claim:
                out.append({"entailment": 0.92, "contradiction": 0.02, "neutral": 0.06})
            elif "99999" in claim:
                out.append({"entailment": 0.03, "contradiction": 0.88, "neutral": 0.09})
            else:
                out.append({"entailment": 0.15, "contradiction": 0.10, "neutral": 0.75})
        return out

    verifier = ClaimVerifier(scorer=fake_scorer)
    evidence = [_candidate("attention_2017", "We used 4000 warmup steps.", logit=4.1)]

    answer = (
        "Training used 4000 warmup steps. "
        "Training used 99999 warmup steps. "
        "The lab served coffee on Fridays."
    )
    report = verifier.verify_answer(answer, evidence)

    assert [c.status for c in report.claims] == [
        "supported",
        "contradicted",
        "unsupported",
    ]
    assert report.claims[0].cited_doc_id == "attention_2017"
    assert report.claims[0].cited_span == "We used 4000 warmup steps."
    assert report.is_grounded is False
