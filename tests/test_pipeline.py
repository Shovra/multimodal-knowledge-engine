from src.retrieval.reranker import RankedCandidate
from src.verification.synthesizer import AnswerSynthesizer, LLMSettings


def test_synthesizer_falls_back_cleanly_on_http_error() -> None:
    synth = AnswerSynthesizer(
        LLMSettings(
            llm_base_url="http://127.0.0.1:9/v1",
            llm_model="test-model",
            llm_timeout_s=0.2,
        )
    )
    candidate = RankedCandidate(
        chunk_id="c1",
        doc_id="attention_2017",
        chunk_type="text",
        section_title="Optimizer",
        page_numbers=[7],
        text="The Transformer models used 4000 warmup steps during training.",
        retrieval_score=0.88,
        rerank_logit=4.5,
        rerank_prob=0.99,
    )
    answer, mode = synth.synthesize("How many warmup steps?", [candidate])
    assert mode == "extractive"
    assert "4000" in answer
