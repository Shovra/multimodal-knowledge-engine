from __future__ import annotations

import statistics
from pathlib import Path

from evals.run_retrieval_eval import load_golden_set
from src.api.service import KnowledgeEngineService, QueryRequest


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(int(round((pct / 100.0) * (len(ordered) - 1))), len(ordered) - 1)
    return ordered[idx]


def main() -> None:
    examples = load_golden_set()
    trace_path = Path("logs/e2e_eval_traces.jsonl")
    if trace_path.exists():
        trace_path.unlink()

    service = KnowledgeEngineService(trace_log_path=trace_path)
    try:
        rows: list[tuple[str, bool, float, bool]] = []
        lat_retrieve: list[float] = []
        lat_rerank: list[float] = []
        lat_synth: list[float] = []
        lat_verify: list[float] = []
        lat_total: list[float] = []
        support_rates: list[float] = []
        grounded_count = 0
        answered_valid = 0
        synth_mode = "extractive"

        for ex in examples:
            req = QueryRequest(
                question=ex.question,
                mode="hybrid",
                top_k=5,
                min_rerank_logit=0.0,
            )
            resp = service.query(req)
            top_logit = (
                resp.citations[0].rerank_logit if resp.citations else -99.0
            )
            rows.append((ex.query_id, ex.must_refuse, top_logit, resp.refused))

            lat_retrieve.append(resp.timings.retrieve_ms)
            lat_rerank.append(resp.timings.rerank_ms)
            lat_total.append(resp.timings.total_ms)

            if not resp.refused:
                synth_mode = resp.synthesis_mode
                lat_synth.append(resp.timings.synthesize_ms)
                lat_verify.append(resp.timings.verify_ms)
                if not ex.must_refuse and resp.verification is not None:
                    answered_valid += 1
                    support_rates.append(resp.verification.support_rate)
                    if resp.verification.is_grounded:
                        grounded_count += 1

        print("\n### Refusal Errors at min_rerank_logit=0.0")
        misses = [r for r in rows if r[1] != r[3]]
        if not misses:
            print("None (100% refusal accuracy).")
        else:
            print("| Query | Must Refuse | Predicted Refused | Top Logit |")
            print("| :--- | :--- | :--- | ---: |")
            for qid, must_ref, logit, pred_ref in misses:
                print(f"| {qid} | {must_ref} | {pred_ref} | {logit:+.2f} |")

        print("\n### Refusal Threshold Calibration Sweep")
        print("| Threshold | Refusal Acc | False Refusals | Trap Leaks |")
        print("| ---: | ---: | ---: | ---: |")
        for thresh in (-1.0, 0.0, 1.0, 2.0, 3.0):
            false_ref = sum(
                1
                for _, must_ref, logit, _ in rows
                if not must_ref and logit < thresh
            )
            trap_leak = sum(
                1
                for _, must_ref, logit, _ in rows
                if must_ref and logit >= thresh
            )
            acc = (len(rows) - false_ref - trap_leak) / max(len(rows), 1)
            print(f"| {thresh:+.1f} | {acc:.2f} | {false_ref} | {trap_leak} |")

        mean_support = statistics.mean(support_rates) if support_rates else 0.0
        grounded_rate = grounded_count / max(answered_valid, 1)

        print(f"\n### End-to-End Synthesis & Faithfulness ({synth_mode})")
        print("| Metric | Value |")
        print("| :--- | ---: |")
        print(f"| Valid Queries Answered | {answered_valid} |")
        print(f"| Mean Claim Support Rate | {mean_support:.2f} |")
        print(f"| Fully Grounded Answers | {grounded_rate:.2f} |")

        print("\n### Stage Latency Breakdown (ms)")
        print("| Stage | p50 (ms) | p95 (ms) |")
        print("| :--- | ---: | ---: |")
        stages = [
            ("Hybrid Retrieval", lat_retrieve),
            ("Cross-Encoder Rerank", lat_rerank),
            ("Answer Synthesis", lat_synth),
            ("NLI Claim Verification", lat_verify),
            ("End-to-End Total", lat_total),
        ]
        for label, vals in stages:
            print(
                f"| {label} | {percentile(vals, 50):.1f} | "
                f"{percentile(vals, 95):.1f} |"
            )
    finally:
        service.close()


if __name__ == "__main__":
    main()
