from __future__ import annotations

import math
from typing import Any

import torch
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class RankedCandidate(BaseModel):
    chunk_id: str
    doc_id: str
    chunk_type: str = "text"
    section_title: str = ""
    doc_context: str = ""
    page_numbers: list[int] = Field(default_factory=list)
    text: str
    retrieval_score: float
    rerank_logit: float
    rerank_prob: float


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def should_refuse(
    candidates: list[RankedCandidate],
    min_logit: float = 0.0,
) -> bool:
    if not candidates:
        return True
    return candidates[0].rerank_logit < min_logit


class CrossEncoderReranker:
    def __init__(self, model_name: str = RERANK_MODEL) -> None:
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

    def score_pairs(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        queries = [query] * len(passages)
        encoded = self.tokenizer(
            queries,
            passages,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        with torch.no_grad():
            logits = self.model(**encoded).logits.squeeze(-1)
        if logits.ndim == 0:
            return [float(logits.item())]
        return [float(v) for v in logits.cpu().tolist()]

    def rerank(
        self,
        query: str,
        points: list[Any],
        top_k: int = 5,
    ) -> list[RankedCandidate]:
        valid = [p for p in points if getattr(p, "payload", None)]
        if not valid:
            return []

        passages = [str(p.payload.get("text", "")) for p in valid]
        logits = self.score_pairs(query, passages)

        ranked: list[RankedCandidate] = []
        for point, logit in zip(valid, logits, strict=True):
            payload = point.payload
            ranked.append(
                RankedCandidate(
                    chunk_id=str(payload.get("chunk_id", "")),
                    doc_id=str(payload.get("doc_id", "")),
                    chunk_type=str(payload.get("chunk_type", "text")),
                    section_title=str(payload.get("section_title", "")),
                    doc_context=str(payload.get("doc_context", "")),
                    page_numbers=list(payload.get("page_numbers", [])),
                    text=str(payload.get("text", "")),
                    retrieval_score=float(getattr(point, "score", 0.0)),
                    rerank_logit=logit,
                    rerank_prob=sigmoid(logit),
                )
            )

        ranked.sort(key=lambda item: item.rerank_logit, reverse=True)
        return ranked[:top_k]
