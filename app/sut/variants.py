"""Named, versioned configurations of the systems under test. An experiment compares variants."""
from __future__ import annotations

from pydantic import BaseModel


class Variant(BaseModel):
    name: str
    kind: str  # "rag" | "agent"
    model: str
    prompt_version: str
    k: int = 3
    effort: str | None = "low"
    description: str = ""


VARIANTS: dict[str, Variant] = {
    v.name: v
    for v in [
        Variant(name="rag-v1-haiku", kind="rag", model="claude-haiku-5-5", prompt_version="v1", k=3,
                description="Baseline RAG: minimal prompt, Haiku 5.5, top-3"),
        Variant(name="rag-v2-haiku", kind="rag", model="claude-haiku-5-5", prompt_version="v2", k=4,
                description="Grounded prompt with abstention, Haiku 5.5, top-4"),
        Variant(name="rag-v2-sonnet", kind="rag", model="claude-sonnet-5-5", prompt_version="v2", k=4,
                description="Grounded prompt with abstention, Sonnet 5.5, top-4"),
        Variant(name="agent-v1-haiku", kind="agent", model="claude-haiku-5-5", prompt_version="v1",
                description="Baseline agent: one-line system prompt, Haiku 5.5"),
        Variant(name="agent-v2-haiku", kind="agent", model="claude-haiku-5-5", prompt_version="v2",
                description="Rule-based system prompt, Haiku 5.5"),
        Variant(name="agent-v2-sonnet", kind="agent", model="claude-sonnet-5-5", prompt_version="v2",
                description="Rule-based system prompt, Sonnet 5.5"),
    ]
}
