from __future__ import annotations

from evals.run_retrieval_eval import (
    compute_mrr,
    is_evidence_hit,
    load_golden_set,
)
from src.retrieval.index import HybridRetriever
from src.retrieval.reranker import CrossEncoderReranker, should_refuse
from src.verification.nli import ClaimVerifier, Granularity


def main() -> None:
    examples = load_golden_set()
    retriever = HybridRetriever()
    reranker = CrossEncoderReranker()
    verifier = ClaimVerifier()

    try:
        answerable = [ex for ex in examples if not ex.must_refuse]
        unanswerable = [ex for ex in examples if ex.must_refuse]

        doc_hits = 0
        evidence_hits = 0
        ranks: list[int | None] = []
        ans_logits: list[float] = []
        trap_logits: list[float] = []
        refusal_correct = 0

        cached_evidence: dict[str, list] = {}

        for ex in answerable:
            raw = retriever.search(
                "structured_chunks", ex.question, mode="hybrid", top_k=15
            )
            ranked = reranker.rerank(ex.question, raw, top_k=5)
            cached_evidence[ex.query_id] = ranked

            if ranked:
                ans_logits.append(ranked[0].rerank_logit)
            if not should_refuse(ranked, min_logit=0.0):
                refusal_correct += 1

            if any(c.doc_id in ex.expected_doc_ids for c in ranked):
                doc_hits += 1

            hit_rank: int | None = None
            for rank, cand in enumerate(ranked, start=1):
                if is_evidence_hit(cand.doc_id, cand.text, ex):
                    hit_rank = rank
                    break
            if hit_rank is not None:
                evidence_hits += 1
            ranks.append(hit_rank)

        for ex in unanswerable:
            raw = retriever.search(
                "structured_chunks", ex.question, mode="hybrid", top_k=15
            )
            ranked = reranker.rerank(ex.question, raw, top_k=5)
            if ranked:
                trap_logits.append(ranked[0].rerank_logit)
            if should_refuse(ranked, min_logit=0.0):
                refusal_correct += 1

        n = max(len(answerable), 1)
        refusal_acc = refusal_correct / max(len(examples), 1)
        avg_ans = sum(ans_logits) / max(len(ans_logits), 1)
        avg_trap = sum(trap_logits) / max(len(trap_logits), 1)

        print("\n### Reranked Retrieval & Refusal Gating")
        print(
            "| Config | Doc R@5 | Evid R@5 | MRR@5 | Ans Logit | Trap Logit | Refusal Acc |"
        )
        print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        print(
            f"| Structured + Hybrid + Rerank | {doc_hits / n:.2f} | "
            f"{evidence_hits / n:.2f} | {compute_mrr(ranks):.2f} | "
            f"{avg_ans:+.2f} | {avg_trap:+.2f} | {refusal_acc:.2f} |"
        )

        test_cases = [
            (
                "q001",
                "The Transformer models used 4000 warmup steps for the learning rate.",
                "supported",
            ),
            (
                "q001",
                "The Transformer models used 50000 warmup steps for training.",
                "contradicted",
            ),
            (
                "q003",
                "DocLayNet contains 80,863 unique pages across document categories.",
                "supported",
            ),
            (
                "q003",
                "DocLayNet contains only 500 pages collected from newspapers.",
                "contradicted",
            ),
        ]

        print(f"\nVerifier backbone: {verifier.model_name}")
        modes: list[Granularity] = ["chunk", "span"]
        for gran in modes:
            correct = 0
            print(f"\n### Claim-Level NLI Stress Test ({gran}-level premise)")
            print("| Query | Expected | Predicted | Entail | Contra | Cited Doc |")
            print("| :--- | :--- | :--- | ---: | ---: | :--- |")
            for qid, claim_text, expected in test_cases:
                report = verifier.verify_answer(
                    claim_text,
                    cached_evidence.get(qid, []),
                    granularity=gran,
                )
                v = report.claims[0]
                if v.status == expected:
                    correct += 1
                print(
                    f"| {qid} | {expected} | {v.status} | "
                    f"{v.entailment_score:.2f} | {v.contradiction_score:.2f} | "
                    f"{v.cited_doc_id or 'none'} |"
                )
            print(f"Accuracy ({gran}): {correct}/{len(test_cases)}")
    finally:
        retriever.close()


if __name__ == "__main__":
    main()
