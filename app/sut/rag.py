"""System under test #1: a LangChain (LCEL) RAG chain over the Northwind docs."""
from __future__ import annotations

import time
from dataclasses import dataclass

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

from app.sut.models import chat_model, text_of, usage_of
from app.sut.retriever import Chunk, default_retriever

PROMPTS: dict[str, str] = {
    # v1: minimal prompt.
    "v1": (
        "You are a support assistant for Northwind Cloud. Answer the question using the context.\n\n"
        "Context:\n{context}\n\nQuestion: {question}"
    ),
    # v2: grounded, concise, explicit abstention.
    "v2": (
        "You are a support assistant for Northwind Cloud. Answer ONLY from the numbered context passages. "
        "Be concise (1-3 sentences) and keep numbers exactly as written. If the context does not contain "
        "the answer, reply exactly: \"I don't know based on the provided documents.\"\n\n"
        "Context:\n{context}\n\nQuestion: {question}"
    ),
}


@dataclass
class RagOutput:
    answer: str
    contexts: list[str]
    context_ids: list[str]
    input_tokens: int
    output_tokens: int
    latency_s: float


def _format(chunks: list[Chunk]) -> str:
    return "\n".join(f"[{i + 1}] {c.text}" for i, c in enumerate(chunks))


def build_chain(model: str, prompt_version: str = "v1", k: int = 3, effort: str | None = None):
    retriever = default_retriever()
    prompt = ChatPromptTemplate.from_messages([("human", PROMPTS[prompt_version])])
    llm = chat_model(model, effort=effort, max_tokens=1500)
    retrieve = RunnableLambda(lambda q: retriever.search(q, k=k))
    return (
        RunnablePassthrough.assign(chunks=lambda x: retrieve.invoke(x["question"]))
        .assign(msg=lambda x: (prompt | llm).invoke({"question": x["question"], "context": _format(x["chunks"])}))
    )


def run_rag(question: str, model: str, prompt_version: str = "v1", k: int = 3, effort: str | None = None) -> RagOutput:
    chain = build_chain(model, prompt_version, k, effort)
    t0 = time.perf_counter()
    out = chain.invoke({"question": question}, config={"run_name": f"rag-{prompt_version}", "tags": [model]})
    latency = time.perf_counter() - t0
    tin, tout = usage_of(out["msg"])
    return RagOutput(
        answer=text_of(out["msg"]).strip(),
        contexts=[c.text for c in out["chunks"]],
        context_ids=[c.id for c in out["chunks"]],
        input_tokens=tin,
        output_tokens=tout,
        latency_s=latency,
    )
