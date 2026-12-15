from __future__ import annotations

import re
from collections.abc import Callable
from typing import Literal

import torch
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.retrieval.reranker import RankedCandidate

NLI_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
ClaimStatus = Literal["supported", "contradicted", "unsupported"]
Granularity = Literal["chunk", "span"]
PairScorer = Callable[[list[tuple[str, str]]], list[dict[str, float]]]

STOP_WORDS = {
    "the", "and", "for", "with", "that", "this", "from", "what",
    "when", "where", "which", "were", "have", "into", "about",
    "across", "their", "there", "these", "those", "does", "used",
    "only", "are", "was", "been", "has", "had", "our", "its",
}


class ClaimVerdict(BaseModel):
    claim: str
    status: ClaimStatus
    entailment_score: float
    contradiction_score: float
    cited_doc_id: str | None = None
    cited_chunk_id: str | None = None
    cited_pages: list[int] = Field(default_factory=list)
    cited_span: str | None = None


class VerificationReport(BaseModel):
    claims: list[ClaimVerdict]
    supported_count: int
    contradicted_count: int
    unsupported_count: int
    support_rate: float
    is_grounded: bool


def normalize_for_nli(text: str) -> str:
    cleaned = re.sub(r"<!--.*?-->", " ", text)
    cleaned = re.sub(r"\\([_*#\[\]()])", r"\1", cleaned)
    cleaned = re.sub(r"(?<=\d),(?=\d{3}\b)", "", cleaned)
    cleaned = re.sub(r"(?<=[A-Za-z])_(?=[A-Za-z])", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def split_claims(answer: str) -> list[str]:
    cleaned = re.sub(r"\s+", " ", answer).strip()
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    return [part.strip() for part in parts if len(part.strip()) >= 8]


def _linearize_table_lines(lines: list[str]) -> list[str]:
    rows: list[list[str]] = []
    for line in lines:
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        if set(stripped) <= {"|", "-", ":", " "}:
            continue
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if any(cells):
            rows.append(cells)

    if not rows:
        return []
    if len(rows) == 1:
        return [", ".join(c for c in rows[0] if c)]

    headers = rows[0]
    spans: list[str] = []
    for row in rows[1:]:
        pairs = []
        for idx, val in enumerate(row):
            if not val:
                continue
            head = headers[idx] if idx < len(headers) and headers[idx] else f"Col{idx}"
            pairs.append(f"{head}: {val}")
        if pairs:
            spans.append("; ".join(pairs))
    return spans


def extract_evidence_spans(chunk_text: str, max_window: int = 2) -> list[str]:
    lines = chunk_text.splitlines()
    table_lines = [ln for ln in lines if ln.lstrip().startswith("|")]
    prose_lines = [ln for ln in lines if not ln.lstrip().startswith("|")]

    spans: list[str] = []
    prose = normalize_for_nli(" ".join(prose_lines))
    if prose:
        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+", prose)
            if len(s.strip()) >= 12
        ]
        spans.extend(sentences)
        for win in range(2, max_window + 1):
            if len(sentences) >= win:
                for i in range(len(sentences) - win + 1):
                    spans.append(" ".join(sentences[i : i + win]))

    for row_span in _linearize_table_lines(table_lines):
        spans.append(normalize_for_nli(row_span))

    if not spans and chunk_text.strip():
        spans.append(normalize_for_nli(chunk_text))

    seen: set[str] = set()
    unique: list[str] = []
    for sp in spans:
        if sp and sp not in seen:
            seen.add(sp)
            unique.append(sp)
    return unique


def _content_tokens(text: str) -> set[str]:
    norm = normalize_for_nli(text).lower()
    raw = re.findall(r"[a-z0-9]+", norm)
    return {t for t in raw if (t.isdigit() or (len(t) >= 3 and t not in STOP_WORDS))}


def _span_relevance(claim: str, span: str) -> float:
    c_tokens = _content_tokens(claim)
    s_tokens = _content_tokens(span)
    if not c_tokens or not s_tokens:
        return 0.0
    overlap = len(c_tokens & s_tokens) / max(len(c_tokens), 1)
    claim_nums = {t for t in c_tokens if t.isdigit()}
    span_nums = {t for t in s_tokens if t.isdigit()}
    num_bonus = 0.25 if (claim_nums and span_nums) else 0.0
    if claim_nums and (claim_nums & span_nums):
        num_bonus = 0.50
    return overlap + num_bonus


def _select_candidate_spans(
    claim: str,
    evidence: list[RankedCandidate],
    granularity: Granularity,
    max_spans: int = 4,
) -> list[tuple[str, RankedCandidate]]:
    if granularity == "chunk":
        return [(normalize_for_nli(chunk.text), chunk) for chunk in evidence]

    pool: list[tuple[float, int, str, RankedCandidate]] = []
    for chunk_idx, chunk in enumerate(evidence):
        for span in extract_evidence_spans(chunk.text):
            score = _span_relevance(claim, span) + (0.15 / (chunk_idx + 1))
            pool.append((score, chunk_idx, span, chunk))

    pool.sort(key=lambda item: item[0], reverse=True)
    return [(span, chunk) for _, _, span, chunk in pool[:max_spans]]


def _build_premise(span: str, src: RankedCandidate) -> str:
    if not src.doc_context:
        return span
    return f"{src.doc_context[:420]} Evidence: {span}"


class ClaimVerifier:
    def __init__(
        self,
        model_name: str = NLI_MODEL,
        scorer: PairScorer | None = None,
    ) -> None:
        self.model_name = model_name
        self._custom_scorer = scorer
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = None
        self.model = None
        self.label_map: dict[int, str] = {}

        if scorer is None:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
            self.model.to(self.device)
            self.model.eval()
            self.label_map = {
                int(idx): str(label).lower()
                for idx, label in self.model.config.id2label.items()
            }

    def score_nli_pairs(
        self,
        pairs: list[tuple[str, str]],
    ) -> list[dict[str, float]]:
        if not pairs:
            return []
        if self._custom_scorer is not None:
            return self._custom_scorer(pairs)

        assert self.tokenizer is not None and self.model is not None
        premises = [normalize_for_nli(p) for p, _ in pairs]
        hypotheses = [normalize_for_nli(h) for _, h in pairs]
        encoded = self.tokenizer(
            premises,
            hypotheses,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        with torch.no_grad():
            logits = self.model(**encoded).logits
            probs = torch.softmax(logits, dim=-1).cpu().tolist()

        results: list[dict[str, float]] = []
        for row in probs:
            results.append(
                {self.label_map[idx]: float(val) for idx, val in enumerate(row)}
            )
        return results

    def verify_answer(
        self,
        answer: str,
        evidence: list[RankedCandidate],
        entailment_threshold: float = 0.50,
        contradiction_threshold: float = 0.55,
        granularity: Granularity = "span",
    ) -> VerificationReport:
        claims = split_claims(answer)
        if not claims:
            return VerificationReport(
                claims=[],
                supported_count=0,
                contradicted_count=0,
                unsupported_count=0,
                support_rate=0.0,
                is_grounded=False,
            )

        verdicts: list[ClaimVerdict] = []
        for claim in claims:
            if not evidence:
                verdicts.append(
                    ClaimVerdict(
                        claim=claim,
                        status="unsupported",
                        entailment_score=0.0,
                        contradiction_score=0.0,
                    )
                )
                continue

            span_items = _select_candidate_spans(
                claim,
                evidence,
                granularity=granularity,
            )
            pairs = [(_build_premise(span, src), claim) for span, src in span_items]
            scores = self.score_nli_pairs(pairs)

            best_ent_idx = max(
                range(len(scores)),
                key=lambda i: scores[i].get("entailment", 0.0),
            )
            best_con_idx = max(
                range(len(scores)),
                key=lambda i: scores[i].get("contradiction", 0.0),
            )

            best_ent = scores[best_ent_idx].get("entailment", 0.0)
            best_con = scores[best_con_idx].get("contradiction", 0.0)

            if best_ent >= entailment_threshold and best_ent >= best_con:
                span_text, src = span_items[best_ent_idx]
                verdicts.append(
                    ClaimVerdict(
                        claim=claim,
                        status="supported",
                        entailment_score=best_ent,
                        contradiction_score=scores[best_ent_idx].get(
                            "contradiction", 0.0
                        ),
                        cited_doc_id=src.doc_id,
                        cited_chunk_id=src.chunk_id,
                        cited_pages=src.page_numbers,
                        cited_span=span_text[:200],
                    )
                )
            elif best_con >= contradiction_threshold:
                span_text, src = span_items[best_con_idx]
                verdicts.append(
                    ClaimVerdict(
                        claim=claim,
                        status="contradicted",
                        entailment_score=scores[best_con_idx].get("entailment", 0.0),
                        contradiction_score=best_con,
                        cited_doc_id=src.doc_id,
                        cited_chunk_id=src.chunk_id,
                        cited_pages=src.page_numbers,
                        cited_span=span_text[:200],
                    )
                )
            else:
                verdicts.append(
                    ClaimVerdict(
                        claim=claim,
                        status="unsupported",
                        entailment_score=best_ent,
                        contradiction_score=best_con,
                    )
                )

        supported = sum(1 for v in verdicts if v.status == "supported")
        contradicted = sum(1 for v in verdicts if v.status == "contradicted")
        unsupported = sum(1 for v in verdicts if v.status == "unsupported")
        rate = supported / len(verdicts)

        return VerificationReport(
            claims=verdicts,
            supported_count=supported,
            contradicted_count=contradicted,
            unsupported_count=unsupported,
            support_rate=rate,
            is_grounded=(contradicted == 0 and supported == len(verdicts)),
        )
