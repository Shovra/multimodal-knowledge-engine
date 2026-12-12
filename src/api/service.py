from __future__ import annotations

import json
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from src.retrieval.index import HybridRetriever, SearchMode
from src.retrieval.reranker import (
    CrossEncoderReranker,
    RankedCandidate,
    should_refuse,
)
from src.verification.nli import ClaimVerifier, VerificationReport
from src.verification.synthesizer import AnswerSynthesizer


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3)
    collection_name: str = "structured_chunks"
    mode: SearchMode = "hybrid"
    top_k: int = Field(default=5, ge=1, le=20)
    min_rerank_logit: float = 0.0


class CitationItem(BaseModel):
    doc_id: str
    chunk_id: str
    chunk_type: str
    section_title: str
    page_numbers: list[int] = Field(default_factory=list)
    rerank_logit: float
    snippet: str


class StageTimings(BaseModel):
    retrieve_ms: float
    rerank_ms: float
    synthesize_ms: float
    verify_ms: float
    total_ms: float


class QueryResponse(BaseModel):
    trace_id: str
    refused: bool
    refusal_reason: str | None = None
    synthesis_mode: str
    answer: str
    verification: VerificationReport | None = None
    citations: list[CitationItem] = Field(default_factory=list)
    timings: StageTimings


class KnowledgeEngineService:
    def __init__(
        self,
        retriever: Any = None,
        reranker: Any = None,
        verifier: Any = None,
        synthesizer: AnswerSynthesizer | None = None,
        trace_log_path: Path | str = "logs/traces.jsonl",
    ) -> None:
        self.retriever = retriever or HybridRetriever()
        self.reranker = reranker or CrossEncoderReranker()
        self.verifier = verifier or ClaimVerifier()
        self.synthesizer = synthesizer or AnswerSynthesizer()
        self.trace_log_path = Path(trace_log_path)

    def close(self) -> None:
        if hasattr(self.retriever, "close"):
            self.retriever.close()

    def _to_citations(
        self,
        candidates: list[RankedCandidate],
    ) -> list[CitationItem]:
        return [
            CitationItem(
                doc_id=c.doc_id,
                chunk_id=c.chunk_id,
                chunk_type=c.chunk_type,
                section_title=c.section_title,
                page_numbers=c.page_numbers,
                rerank_logit=round(c.rerank_logit, 4),
                snippet=c.text[:240],
            )
            for c in candidates
        ]

    def _log_trace(
        self,
        req: QueryRequest,
        resp: QueryResponse,
        top_logit: float | None,
    ) -> None:
        self.trace_log_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "trace_id": resp.trace_id,
            "question": req.question,
            "mode": req.mode,
            "refused": resp.refused,
            "synthesis_mode": resp.synthesis_mode,
            "top_logit": top_logit,
            "support_rate": (
                resp.verification.support_rate
                if resp.verification is not None
                else None
            ),
            "timings_ms": resp.timings.model_dump(),
        }
        with self.trace_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

    def query(self, req: QueryRequest) -> QueryResponse:
        trace_id = uuid.uuid4().hex[:12]
        t_start = time.perf_counter()

        t0 = time.perf_counter()
        raw_points = self.retriever.search(
            req.collection_name,
            req.question,
            mode=req.mode,
            top_k=max(req.top_k * 3, 15),
        )
        retrieve_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        ranked = self.reranker.rerank(
            req.question,
            raw_points,
            top_k=req.top_k,
        )
        rerank_ms = (time.perf_counter() - t1) * 1000.0
        top_logit = ranked[0].rerank_logit if ranked else None

        if should_refuse(ranked, min_logit=req.min_rerank_logit):
            total_ms = (time.perf_counter() - t_start) * 1000.0
            resp = QueryResponse(
                trace_id=trace_id,
                refused=True,
                refusal_reason=(
                    "Insufficient evidence in indexed documents "
                    f"(top_logit={top_logit})."
                ),
                synthesis_mode="refused",
                answer=(
                    "I cannot answer this question from the indexed "
                    "documents because no sufficiently relevant evidence "
                    "was found."
                ),
                verification=None,
                citations=self._to_citations(ranked[:2]),
                timings=StageTimings(
                    retrieve_ms=round(retrieve_ms, 2),
                    rerank_ms=round(rerank_ms, 2),
                    synthesize_ms=0.0,
                    verify_ms=0.0,
                    total_ms=round(total_ms, 2),
                ),
            )
            self._log_trace(req, resp, top_logit)
            return resp

        t2 = time.perf_counter()
        answer, synth_mode = self.synthesizer.synthesize(req.question, ranked)
        synthesize_ms = (time.perf_counter() - t2) * 1000.0

        t3 = time.perf_counter()
        report = self.verifier.verify_answer(answer, ranked)
        verify_ms = (time.perf_counter() - t3) * 1000.0

        total_ms = (time.perf_counter() - t_start) * 1000.0
        resp = QueryResponse(
            trace_id=trace_id,
            refused=False,
            synthesis_mode=synth_mode,
            answer=answer,
            verification=report,
            citations=self._to_citations(ranked),
            timings=StageTimings(
                retrieve_ms=round(retrieve_ms, 2),
                rerank_ms=round(rerank_ms, 2),
                synthesize_ms=round(synthesize_ms, 2),
                verify_ms=round(verify_ms, 2),
                total_ms=round(total_ms, 2),
            ),
        )
        self._log_trace(req, resp, top_logit)
        return resp
