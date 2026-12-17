"""RAG metrics (Ragas-style algorithms) with Claude as the judge.

- faithfulness       = supported claims / claims in the answer (claims checked against retrieved context)
- answer_relevancy   = mean cos(question, questions regenerated from the answer) x non-committal flag
- context_precision  = rank-weighted precision: mean of precision@k over ranks holding a relevant chunk
- context_recall     = reference-answer claims attributable to the retrieved context / all reference claims

Each judge call returns a schema-validated verdict (structured outputs) that keeps the per-claim
evidence, so a low score comes with its own bug report.
"""
from __future__ import annotations

import re

from pydantic import BaseModel, Field

from app.config import get_settings
from app.llm import CallMeter, get_judge, register_fake
from app.metrics.text import cosine
from app.sut.retriever import tokenize

ABSTAIN = "i don't know"


def _ctx(contexts: list[str]) -> str:
    return "\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))


def _section(text: str, name: str) -> str:
    m = re.search(rf"### {name}\n(.*?)(?=\n### |\Z)", text, re.S)
    return m.group(1).strip() if m else ""


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 3]


def _overlap(a: str, b: str) -> float:
    ta = set(tokenize(a))
    return len(ta & set(tokenize(b))) / len(ta) if ta else 0.0


# ---------------- faithfulness ----------------

class Claim(BaseModel):
    claim: str = Field(description="One atomic, self-contained factual claim from the answer")
    reasoning: str = Field(description="Brief justification citing the passage")
    supported: bool = Field(description="True only if the context passages entail the claim")
    passage: int | None = Field(description="1-based index of the supporting passage, or null")


class FaithfulnessVerdict(BaseModel):
    claims: list[Claim]


FAITH_SYS = (
    "You are a strict fact-checking judge. Decompose the ANSWER into atomic factual claims (resolve pronouns, "
    "keep numbers and units verbatim, ignore hedges and greetings, and produce no claims for an abstention such "
    "as \"I don't know\"). For each claim decide whether the numbered CONTEXT passages entail it. A claim with "
    "any detail not stated in the context is unsupported. Use only the context, never outside knowledge."
)


def faithfulness(question: str, answer: str, contexts: list[str], meter: CallMeter | None = None) -> tuple[float | None, dict]:
    if not answer.strip():
        return 0.0, {"claims": [], "note": "empty answer"}
    v = get_judge().structured(
        model=get_settings().metric_judge_model,
        system=FAITH_SYS,
        user=f"### Question\n{question}\n### Context\n{_ctx(contexts)}\n### Answer\n{answer}",
        schema=FaithfulnessVerdict,
        purpose="faithfulness",
        meter=meter,
    )
    if not v.claims:
        return 1.0, {"claims": [], "note": "no factual claims (abstention)"}
    score = sum(c.supported for c in v.claims) / len(v.claims)
    return score, {"claims": [c.model_dump() for c in v.claims],
                   "unsupported": [c.claim for c in v.claims if not c.supported]}


@register_fake(FaithfulnessVerdict)
def _fake_faith(system: str, user: str) -> FaithfulnessVerdict:
    answer, ctx = _section(user, "Answer"), _section(user, "Context")
    if ABSTAIN in answer.lower():
        return FaithfulnessVerdict(claims=[])
    passages = [p for p in ctx.split("\n") if p.strip()]
    claims = []
    for s in _sentences(answer):
        best = max(range(len(passages)), key=lambda i: _overlap(s, passages[i]), default=None)
        ok = best is not None and _overlap(s, passages[best]) >= 0.6
        claims.append(Claim(claim=s, reasoning="lexical overlap (fake judge)", supported=ok,
                            passage=(best + 1) if ok and best is not None else None))
    return FaithfulnessVerdict(claims=claims)


# ---------------- answer relevancy ----------------

class GeneratedQuestions(BaseModel):
    questions: list[str] = Field(description="3 questions that the answer would directly answer")
    noncommittal: bool = Field(description="True if the answer is evasive, vague or an abstention")


RELEV_SYS = (
    "Read the ANSWER only. Write 3 distinct questions that this answer directly and completely answers. "
    "Then flag noncommittal=true if the answer is evasive, vague, or an 'I don't know' style abstention."
)


def answer_relevancy(question: str, answer: str, meter: CallMeter | None = None) -> tuple[float | None, dict]:
    if not answer.strip():
        return 0.0, {"note": "empty answer"}
    v = get_judge().structured(
        model=get_settings().metric_judge_model,
        system=RELEV_SYS,
        user=f"### Answer\n{answer}",
        schema=GeneratedQuestions,
        purpose="answer_relevancy",
        meter=meter,
    )
    if not v.questions:
        return 0.0, {"questions": [], "noncommittal": v.noncommittal}
    sims = [cosine(question, q) for q in v.questions]
    score = 0.0 if v.noncommittal else sum(sims) / len(sims)
    return score, {"questions": v.questions, "similarities": sims, "noncommittal": v.noncommittal}


@register_fake(GeneratedQuestions)
def _fake_relev(system: str, user: str) -> GeneratedQuestions:
    answer = _section(user, "Answer")
    sents = _sentences(answer)[:3] or [answer]
    return GeneratedQuestions(questions=[f"What about: {s}" for s in sents], noncommittal=ABSTAIN in answer.lower())


# ---------------- context precision ----------------

class ChunkVerdict(BaseModel):
    index: int = Field(description="1-based passage index")
    reasoning: str
    relevant: bool = Field(description="True if the passage was useful for arriving at the reference answer")


class ContextVerdicts(BaseModel):
    verdicts: list[ChunkVerdict]


PREC_SYS = (
    "For each numbered CONTEXT passage, decide whether it was useful for arriving at the REFERENCE answer to the "
    "QUESTION. Return exactly one verdict per passage, in order."
)


def average_precision(rel: list[bool]) -> float:
    hits, total = 0, 0.0
    for k, r in enumerate(rel, start=1):
        if r:
            hits += 1
            total += hits / k
    return total / hits if hits else 0.0


def context_precision(question: str, reference: str, contexts: list[str], meter: CallMeter | None = None) -> tuple[float | None, dict]:
    if not contexts:
        return 0.0, {"note": "no contexts retrieved"}
    v = get_judge().structured(
        model=get_settings().metric_judge_model,
        system=PREC_SYS,
        user=f"### Question\n{question}\n### Reference\n{reference}\n### Context\n{_ctx(contexts)}",
        schema=ContextVerdicts,
        purpose="context_precision",
        meter=meter,
    )
    by_idx = {c.index: c.relevant for c in v.verdicts}
    rel = [bool(by_idx.get(i + 1, False)) for i in range(len(contexts))]
    return average_precision(rel), {"relevance": rel}


@register_fake(ContextVerdicts)
def _fake_prec(system: str, user: str) -> ContextVerdicts:
    ref = _section(user, "Reference")
    passages = [p for p in _section(user, "Context").split("\n") if p.strip()]
    return ContextVerdicts(verdicts=[
        ChunkVerdict(index=i + 1, reasoning="fake", relevant=_overlap(ref, p) >= 0.35) for i, p in enumerate(passages)
    ])


# ---------------- context recall ----------------

class RefClaim(BaseModel):
    claim: str
    attributed: bool = Field(description="True if the context passages support this reference claim")


class RecallVerdict(BaseModel):
    claims: list[RefClaim]


RECALL_SYS = (
    "Split the REFERENCE answer into atomic factual claims. For each, decide whether the numbered CONTEXT "
    "passages contain the information needed to support it."
)


def context_recall(question: str, reference: str, contexts: list[str], meter: CallMeter | None = None) -> tuple[float | None, dict]:
    if not reference.strip():
        return None, {"note": "no reference (unanswerable item)"}
    v = get_judge().structured(
        model=get_settings().metric_judge_model,
        system=RECALL_SYS,
        user=f"### Question\n{question}\n### Reference\n{reference}\n### Context\n{_ctx(contexts)}",
        schema=RecallVerdict,
        purpose="context_recall",
        meter=meter,
    )
    if not v.claims:
        return None, {"claims": []}
    return sum(c.attributed for c in v.claims) / len(v.claims), {"claims": [c.model_dump() for c in v.claims]}


@register_fake(RecallVerdict)
def _fake_recall(system: str, user: str) -> RecallVerdict:
    ref, ctx = _section(user, "Reference"), _section(user, "Context")
    return RecallVerdict(claims=[RefClaim(claim=s, attributed=_overlap(s, ctx) >= 0.6) for s in _sentences(ref)])


# ---------------- deterministic checks ----------------

def abstention_correct(answer: str, answerable: bool) -> float:
    """1 if the system abstained exactly when it should have."""
    abstained = ABSTAIN in answer.lower() or "do not know" in answer.lower()
    return float(abstained != answerable)
