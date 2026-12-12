from __future__ import annotations

import re
from collections.abc import Callable
from typing import Literal

import torch
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.retrieval.reranker import RankedCandidate

NLI_MODEL = "cross-encoder/nli-MiniLM2-L6-H768"
ClaimStatus = Literal["supported", "contradicted", "unsupported"]
PairScorer = Callable[[list[tuple[str, str]]], list[dict[str, float]]]


class ClaimVerdict(BaseModel):
    claim: str
    status: ClaimStatus
    entailment_score: float
    contradiction_score: float
    cited_doc_id: str | None = None
    cited_chunk_id: str | None = None
    cited_pages: list[int] = Field(default_factory=list)


class VerificationReport(BaseModel):
    claims: list[ClaimVerdict]
    supported_count: int
    contradicted_count: int
    unsupported_count: int
    support_rate: float
    is_grounded: bool


def split_claims(answer: str) -> list[str]:
    cleaned = re.sub(r"\s+", " ", answer).strip()
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    return [part.strip() for part in parts if len(part.strip()) >= 8]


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
        premises = [p for p, _ in pairs]
        hypotheses = [h for _, h in pairs]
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

            pairs = [(chunk.text, claim) for chunk in evidence]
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
                src = evidence[best_ent_idx]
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
                    )
                )
            elif best_con >= contradiction_threshold:
                src = evidence[best_con_idx]
                verdicts.append(
                    ClaimVerdict(
                        claim=claim,
                        status="contradicted",
                        entailment_score=scores[best_con_idx].get("entailment", 0.0),
                        contradiction_score=best_con,
                        cited_doc_id=src.doc_id,
                        cited_chunk_id=src.chunk_id,
                        cited_pages=src.page_numbers,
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
