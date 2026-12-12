from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.service import KnowledgeEngineService
from src.retrieval.reranker import RankedCandidate
from src.verification.nli import ClaimVerifier
from src.verification.synthesizer import AnswerSynthesizer, LLMSettings


class _FakeRetriever:
    def search(self, collection_name: str, query: str, mode: str, top_k: int):
        return [
            SimpleNamespace(
                score=0.82,
                payload={
                    "chunk_id": "c1",
                    "doc_id": "attention_2017",
                    "chunk_type": "text",
                    "section_title": "Optimizer",
                    "page_numbers": [7],
                    "text": "We used Adam with 4000 warmup steps during training.",
                },
            )
        ]


class _FakeReranker:
    def __init__(self, logit: float) -> None:
        self.logit = logit

    def rerank(self, query: str, points: list, top_k: int):
        return [
            RankedCandidate(
                chunk_id="c1",
                doc_id="attention_2017",
                chunk_type="text",
                section_title="Optimizer",
                page_numbers=[7],
                text="We used Adam with 4000 warmup steps during training.",
                retrieval_score=0.82,
                rerank_logit=self.logit,
                rerank_prob=0.95 if self.logit > 0 else 0.01,
            )
        ]


def _fake_nli(pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
    return [
        {"entailment": 0.91, "contradiction": 0.02, "neutral": 0.07}
        for _ in pairs
    ]


def test_health_and_grounded_query(tmp_path: Path) -> None:
    trace_file = tmp_path / "traces.jsonl"
    service = KnowledgeEngineService(
        retriever=_FakeRetriever(),
        reranker=_FakeReranker(logit=4.2),
        verifier=ClaimVerifier(scorer=_fake_nli),
        synthesizer=AnswerSynthesizer(
            LLMSettings(llm_base_url=None, llm_model=None)
        ),
        trace_log_path=trace_file,
    )
    client = TestClient(create_app(engine=service))

    assert client.get("/health").json() == {"status": "ok"}

    resp = client.post(
        "/query",
        json={"question": "How many warmup steps did Adam use?"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["refused"] is False
    assert "4000" in body["answer"]
    assert body["verification"]["is_grounded"] is True
    assert body["citations"][0]["doc_id"] == "attention_2017"

    lines = trace_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    trace = json.loads(lines[0])
    assert trace["refused"] is False
    assert trace["trace_id"] == body["trace_id"]


def test_unanswerable_query_triggers_refusal(tmp_path: Path) -> None:
    trace_file = tmp_path / "traces.jsonl"
    service = KnowledgeEngineService(
        retriever=_FakeRetriever(),
        reranker=_FakeReranker(logit=-5.8),
        verifier=ClaimVerifier(scorer=_fake_nli),
        synthesizer=AnswerSynthesizer(
            LLMSettings(llm_base_url=None, llm_model=None)
        ),
        trace_log_path=trace_file,
    )
    client = TestClient(create_app(engine=service))

    resp = client.post(
        "/query",
        json={"question": "What was NVIDIA revenue in Q4 2025?"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["refused"] is True
    assert body["verification"] is None
    assert body["synthesis_mode"] == "refused"
