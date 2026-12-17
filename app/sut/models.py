"""Chat-model factory for the systems under test: ChatAnthropic live, a heuristic fake otherwise."""
from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.config import get_settings


def chat_model(model: str, effort: str | None = None, max_tokens: int = 4000) -> BaseChatModel:
    s = get_settings()
    if s.fake:
        return HeuristicFakeChat(model_id=model)
    from langchain_anthropic import ChatAnthropic

    kwargs: dict[str, Any] = {"model": model, "max_tokens": max_tokens, "max_retries": 2}
    if effort:
        kwargs["effort"] = effort
    if s.anthropic_api_key:
        kwargs["api_key"] = s.anthropic_api_key
    return ChatAnthropic(**kwargs)


_ORDER = re.compile(r"\bORD-\d{4}\b")


class HeuristicFakeChat(BaseChatModel):
    """Deterministic stand-in. RAG: extractive answer from context. Agent: keyword tool router.

    Lets CI and tests run the whole pipeline (and produce non-trivial metric values) with no API key.
    """

    model_id: str = "fake"
    tools: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "heuristic-fake"

    def bind_tools(self, tools, **kwargs):  # type: ignore[override]
        names = [getattr(t, "name", None) or t["name"] for t in tools]
        return self.model_copy(update={"tools": names})

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        msg = self._agent_step(messages) if self.tools else self._rag_answer(messages)
        msg.usage_metadata = {"input_tokens": sum(len(str(m.content)) for m in messages) // 4,
                              "output_tokens": len(str(msg.content)) // 4 + 10, "total_tokens": 0}
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def _rag_answer(self, messages: list[BaseMessage]) -> AIMessage:
        text = str(messages[-1].content)
        ctx = text.split("Context:", 1)[-1].split("Question:", 1)[0]
        q = text.split("Question:", 1)[-1]
        from app.sut.retriever import tokenize

        qt = set(tokenize(q))
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", ctx) if len(s.strip()) > 20]
        sents.sort(key=lambda s: -len(qt & set(tokenize(s))))
        best = [s for s in sents[:2] if qt & set(tokenize(s))]
        answer = " ".join(best) if best else "I don't know based on the provided documents."
        return AIMessage(content=re.sub(r"^\[\d+\]\s*", "", answer))

    def _agent_step(self, messages: list[BaseMessage]) -> AIMessage:
        user = next(str(m.content) for m in messages if m.type == "human")
        done = [m for m in messages if isinstance(m, ToolMessage)]
        called = {m.name for m in done}
        low = user.lower()
        order = _ORDER.search(user)
        plan: list[tuple[str, dict]] = []
        if order:
            plan.append(("get_order", {"order_id": order.group(0)}))
            if "refund" in low:
                plan.append(("calculate_refund", {"order_id": order.group(0)}))
        if any(w in low for w in ("ticket", "escalate", "broken", "outage", "down")):
            prio = "P1" if any(w in low for w in ("outage", "down", "urgent")) else "P3"
            plan.append(("create_ticket", {"summary": user[:80], "priority": prio}))
        if not plan:
            plan.append(("search_docs", {"query": user}))
        for name, args in plan:
            if name in self.tools and name not in called:
                return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{name}_{len(done)}"}])
        summary = "; ".join(f"{m.name}: {str(m.content)[:160]}" for m in done)
        return AIMessage(content=f"Here is what I found. {summary}")


def usage_of(msg: Any) -> tuple[int, int]:
    um = getattr(msg, "usage_metadata", None) or {}
    return int(um.get("input_tokens", 0) or 0), int(um.get("output_tokens", 0) or 0)


def text_of(msg: Any) -> str:
    c = getattr(msg, "content", msg)
    if isinstance(c, str):
        return c
    return "".join(b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text")


__all__ = ["chat_model", "usage_of", "text_of", "HeuristicFakeChat", "json"]
