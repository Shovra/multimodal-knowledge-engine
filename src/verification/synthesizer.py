from __future__ import annotations

import re

import httpx
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.retrieval.reranker import RankedCandidate

STOP_WORDS = {
    "the", "and", "for", "with", "that", "this", "from", "what",
    "when", "where", "which", "were", "have", "into", "about",
    "according", "their", "there", "these", "those", "does",
}


class LLMSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_base_url: str | None = None
    llm_api_key: str = "local"
    llm_model: str | None = None
    llm_timeout_s: float = 30.0


def _tokenize(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if len(w) >= 3 and w not in STOP_WORDS}


def _extract_units(chunk_text: str) -> list[str]:
    units: list[str] = []
    for raw_line in chunk_text.splitlines():
        line = raw_line.strip()
        if not line or set(line) <= {"|", "-", ":", " "}:
            continue
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|") if c.strip()]
            if cells:
                units.append(" | ".join(cells) + ".")
        else:
            parts = re.split(r"(?<=[.!?])\s+", line)
            for part in parts:
                cleaned = part.strip()
                if len(cleaned) >= 15:
                    if cleaned[-1] not in ".!?":
                        cleaned += "."
                    units.append(cleaned)
    return units


def extractive_synthesize(
    question: str,
    candidates: list[RankedCandidate],
    max_sentences: int = 2,
) -> str:
    if not candidates:
        return ""
    q_tokens = _tokenize(question)
    scored: list[tuple[float, str]] = []

    for rank, cand in enumerate(candidates[:3]):
        rank_bonus = 0.25 / (rank + 1)
        for unit in _extract_units(cand.text):
            u_tokens = _tokenize(unit)
            if not u_tokens:
                continue
            overlap = len(q_tokens & u_tokens) / max(len(q_tokens), 1)
            scored.append((overlap + rank_bonus, unit))

    if not scored:
        snippet = candidates[0].text.strip()[:300]
        return snippet if snippet.endswith(".") else snippet + "."

    scored.sort(key=lambda item: item[0], reverse=True)
    chosen: list[str] = []
    for _, text in scored:
        if text not in chosen:
            chosen.append(text)
        if len(chosen) >= max_sentences:
            break
    return " ".join(chosen)


class AnswerSynthesizer:
    def __init__(self, settings: LLMSettings | None = None) -> None:
        self.settings = settings or LLMSettings()

    @property
    def mode(self) -> str:
        if self.settings.llm_base_url and self.settings.llm_model:
            return f"llm:{self.settings.llm_model}"
        return "extractive"

    def synthesize(
        self,
        question: str,
        candidates: list[RankedCandidate],
    ) -> tuple[str, str]:
        if not candidates:
            return "", self.mode

        if self.settings.llm_base_url and self.settings.llm_model:
            llm_answer = self._call_openai_compatible(question, candidates)
            if llm_answer:
                return llm_answer, self.mode

        return extractive_synthesize(question, candidates), "extractive"

    def _call_openai_compatible(
        self,
        question: str,
        candidates: list[RankedCandidate],
    ) -> str | None:
        assert self.settings.llm_base_url is not None
        assert self.settings.llm_model is not None

        context_blocks = [
            f"[{i}] ({c.doc_id}, pages={c.page_numbers})\n{c.text}"
            for i, c in enumerate(candidates[:4], start=1)
        ]
        prompt = (
            "Answer the question using ONLY the provided context. "
            "Write 1-3 concise factual sentences. Do not invent facts.\n\n"
            f"Context:\n{chr(10).join(context_blocks)}\n\n"
            f"Question: {question}"
        )
        url = f"{self.settings.llm_base_url.rstrip('/')}/chat/completions"
        headers = {"Authorization": f"Bearer {self.settings.llm_api_key}"}
        payload = {
            "model": self.settings.llm_model,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a strictly grounded technical assistant.",
                },
                {"role": "user", "content": prompt},
            ],
        }
        try:
            resp = httpx.post(
                url,
                headers=headers,
                json=payload,
                timeout=self.settings.llm_timeout_s,
            )
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            return str(content).strip()
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError):
            return None
