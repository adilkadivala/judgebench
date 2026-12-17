"""Claude access for judges (Anthropic SDK, structured outputs) plus spend accounting.

Judges call the Anthropic SDK directly with `messages.parse(output_format=PydanticModel)` so every
judge verdict is schema-validated. The systems under test use LangChain/LangGraph (see app/sut).
Every call is priced and written to the spend ledger; `check_budget()` enforces the spend caps.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Protocol, TypeVar

from pydantic import BaseModel

from app import db
from app.config import get_settings
from app.pricing import cost_usd

T = TypeVar("T", bound=BaseModel)

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class SpendCapExceeded(RuntimeError):
    pass


class JudgeError(RuntimeError):
    """Judge could not produce a valid verdict (refusal, truncation, parse failure). Fail closed."""


def check_budget() -> None:
    s = get_settings()
    day_start = time.time() - 86_400
    if db.spend_since(day_start) >= s.daily_spend_cap_usd:
        raise SpendCapExceeded(f"daily spend cap ${s.daily_spend_cap_usd:.2f} reached")
    if db.spend_total() >= s.total_spend_cap_usd:
        raise SpendCapExceeded(f"total spend cap ${s.total_spend_cap_usd:.2f} reached")


@dataclass
class CallMeter:
    """Accumulates cost/latency for one unit of work (an eval item, an online trace)."""

    cost: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    calls: list[dict] = field(default_factory=list)

    def add(self, model: str, purpose: str, input_tokens: int, output_tokens: int) -> float:
        c = cost_usd(model, input_tokens, output_tokens)
        self.cost += c
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.calls.append({"model": model, "purpose": purpose, "in": input_tokens, "out": output_tokens})
        if not get_settings().fake:
            db.record_spend(model, purpose, input_tokens, output_tokens, c)
        return c


class Judge(Protocol):
    def structured(
        self, *, model: str, system: str, user: str, schema: type[T], purpose: str, meter: CallMeter | None = None
    ) -> T: ...


class ClaudeJudge:
    def __init__(self) -> None:
        import anthropic

        s = get_settings()
        from app.tracing import wrap_client

        client = anthropic.Anthropic(api_key=s.anthropic_api_key) if s.anthropic_api_key else anthropic.Anthropic()
        self._client = wrap_client(client)
        self._effort = s.judge_effort

    def structured(self, *, model, system, user, schema, purpose, meter=None):
        check_budget()
        kwargs = dict(
            model=model,
            max_tokens=8000,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_format=schema,
            output_config={"effort": self._effort},
        )
        if model.startswith("claude-sonnet-5-5") or model.startswith("claude-opus-5"):
            # Server-side refusal fallback: a declined judge call is retried on a substitute model.
            resp = self._client.beta.messages.parse(betas=[FALLBACK_BETA], fallbacks="default", **kwargs)
        else:
            resp = self._client.messages.parse(**kwargs)
        u = resp.usage
        (meter or CallMeter()).add(model, purpose, u.input_tokens, u.output_tokens)
        if resp.stop_reason in ("refusal", "max_tokens") or resp.parsed_output is None:
            raise JudgeError(f"judge returned stop_reason={resp.stop_reason}")
        return resp.parsed_output


FakeHandler = Callable[[str, str], BaseModel]


class FakeJudge:
    """Deterministic judge for tests and keyless runs. Metric modules register a handler per schema."""

    handlers: dict[type, FakeHandler] = {}

    def structured(self, *, model, system, user, schema, purpose, meter=None):
        handler = self.handlers.get(schema)
        if handler is None:
            raise JudgeError(f"no fake handler for {schema.__name__}")
        if meter is not None:
            meter.add(model, purpose, len(user) // 4, 50)
        return handler(system, user)


def register_fake(schema: type[T]) -> Callable[[Callable[[str, str], T]], Callable[[str, str], T]]:
    def deco(fn):
        FakeJudge.handlers[schema] = fn
        return fn

    return deco


_judge_override: Judge | None = None
_claude_judge: ClaudeJudge | None = None


def set_judge(j: Judge | None) -> None:
    global _judge_override
    _judge_override = j


def get_judge() -> Judge:
    global _claude_judge
    if _judge_override is not None:
        return _judge_override
    if get_settings().fake:
        return FakeJudge()
    if _claude_judge is None:
        _claude_judge = ClaudeJudge()
    return _claude_judge
