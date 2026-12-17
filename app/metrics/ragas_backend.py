"""Optional Ragas backend (METRIC_BACKEND=ragas), wired to Claude as the judge via LangChain.

The default backend is the native one in app/metrics/rag.py (same algorithms, structured outputs,
per-claim evidence kept, cheaper to audit). This adapter exists to cross-check the native metrics
against the reference library on the same items.
"""
from __future__ import annotations

import warnings
from functools import lru_cache

from langchain_core.embeddings import Embeddings

from app.config import get_settings
from app.metrics.text import embed


class LexicalEmbeddings(Embeddings):
    """LangChain Embeddings over the local hashed n-gram vectors (Claude has no embeddings API)."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return embed(text)


@lru_cache
def _metrics():
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    from langchain_anthropic import ChatAnthropic
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall, ResponseRelevancy

    s = get_settings()
    chat = ChatAnthropic(model=s.metric_judge_model, max_tokens=4000, effort=s.judge_effort,
                         **({"api_key": s.anthropic_api_key} if s.anthropic_api_key else {}))
    # API version 2026-10-21 rejects sampling params, so Ragas must not set temperature.
    llm = LangchainLLMWrapper(chat, bypass_temperature=True)
    emb = LangchainEmbeddingsWrapper(LexicalEmbeddings())
    return {
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": ResponseRelevancy(llm=llm, embeddings=emb),
        "context_precision": LLMContextPrecisionWithReference(llm=llm),
        "context_recall": LLMContextRecall(llm=llm),
    }


def ragas_scores(question: str, answer: str, contexts: list[str], reference: str) -> dict[str, float | None]:
    from ragas.dataset_schema import SingleTurnSample

    sample = SingleTurnSample(user_input=question, response=answer, retrieved_contexts=contexts,
                              reference=reference or "The documents do not contain this information.")
    out: dict[str, float | None] = {}
    for name, metric in _metrics().items():
        try:
            out[name] = float(metric.single_turn_score(sample))
        except Exception:  # fail closed: a judge failure is an abstention, not a score
            out[name] = None
    return out
