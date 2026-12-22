"""System under test #2: a LangGraph tool-using support agent.

Tools act on a per-episode in-memory `Env`, so the evaluator can check the *end state*
(was a ticket created with the right priority? was the refund computed?) not just the text.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from datetime import date
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from app.sut.models import chat_model, text_of, usage_of
from app.sut.retriever import default_retriever

TODAY = date(2026, 12, 1)  # frozen clock so refund windows are deterministic

ORDERS: dict[str, dict[str, Any]] = {
    "ORD-1001": {"plan": "team", "billing": "monthly", "amount": 120.0, "charged_on": "2026-11-25", "status": "paid"},
    "ORD-1002": {"plan": "team", "billing": "monthly", "amount": 60.0, "charged_on": "2026-11-01", "status": "paid"},
    "ORD-1003": {"plan": "team", "billing": "annual", "amount": 1200.0, "charged_on": "2026-11-10", "status": "paid"},
    "ORD-1004": {"plan": "team", "billing": "annual", "amount": 2400.0, "charged_on": "2026-06-01", "status": "paid"},
    "ORD-1005": {"plan": "enterprise", "billing": "annual", "amount": 30000.0, "charged_on": "2026-03-15", "status": "paid"},
}

SYSTEM_PROMPTS = {
    "v1": "You are Northwind Cloud's support agent. Use the tools to help the customer.",
    "v2": (
        "You are Northwind Cloud's support agent. Rules: look up an order with get_order before discussing it; "
        "use calculate_refund for any refund amount (never compute it yourself); create a ticket only for "
        "incidents or explicit escalation requests (P1 = production outage, P2 = degraded feature, P3 = other); "
        "use search_docs for policy questions. Call each tool at most once per need, then answer in 1-3 sentences."
    ),
}


@dataclass
class Env:
    tickets: list[dict] = field(default_factory=list)
    # ToolNode runs the tool calls of one AI message concurrently; ticket ids must not collide.
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    refunds: list[dict] = field(default_factory=list)

    def state(self) -> dict:
        return {"tickets": self.tickets, "refunds": self.refunds}


def refund_for(order: dict) -> dict:
    charged = date.fromisoformat(order["charged_on"])
    days = (TODAY - charged).days
    if order["plan"] == "enterprise":
        return {"eligible": False, "amount": 0.0, "reason": "Enterprise refunds follow the signed order form."}
    if order["billing"] == "monthly":
        if days <= 14:
            return {"eligible": True, "amount": order["amount"], "reason": f"Within 14 days ({days} days)."}
        return {"eligible": False, "amount": 0.0, "reason": f"Monthly charge older than 14 days ({days} days)."}
    if days <= 30:
        return {"eligible": True, "amount": order["amount"], "reason": f"Annual plan within 30 days ({days} days)."}
    months_used = days // 30 + (1 if days % 30 else 0)
    unused = max(0, 12 - months_used)
    amount = round(order["amount"] * unused / 12 * 0.9, 2)
    return {"eligible": unused > 0, "amount": amount, "reason": f"Pro rata {unused} unused months minus 10% fee."}


def make_tools(env: Env):
    @tool
    def search_docs(query: str) -> str:
        """Search Northwind Cloud policy documentation. Returns the top passages."""
        return "\n".join(f"- {c.text}" for c in default_retriever().search(query, k=2)) or "No results."

    @tool
    def get_order(order_id: str) -> str:
        """Look up an order by id (format ORD-1234). Returns plan, billing period, amount and charge date."""
        o = ORDERS.get(order_id.strip().upper())
        return str({"order_id": order_id, **o}) if o else f"Order {order_id} not found."

    @tool
    def calculate_refund(order_id: str) -> str:
        """Compute refund eligibility and amount for an order according to the refund policy."""
        o = ORDERS.get(order_id.strip().upper())
        if not o:
            return f"Order {order_id} not found."
        r = refund_for(o) | {"order_id": order_id}
        env.refunds.append(r)
        return str(r)

    @tool
    def create_ticket(summary: str, priority: str) -> str:
        """Create a support ticket. priority must be one of P1, P2, P3."""
        p = priority.strip().upper()
        if p not in {"P1", "P2", "P3"}:
            return "Error: priority must be P1, P2 or P3."
        with env.lock:
            tid = f"TCK-{len(env.tickets) + 1:03d}"
            env.tickets.append({"id": tid, "summary": summary, "priority": p})
        return f"Created {tid} with priority {p}."

    return [search_docs, get_order, calculate_refund, create_ticket]


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


@dataclass
class AgentOutput:
    answer: str
    tool_calls: list[dict]
    final_state: dict
    steps: int
    input_tokens: int
    output_tokens: int
    latency_s: float
    hit_step_limit: bool


def build_graph(model: str, prompt_version: str, env: Env, effort: str | None = None):
    tools = make_tools(env)
    llm = chat_model(model, effort=effort, max_tokens=2000).bind_tools(tools)
    system = SystemMessage(SYSTEM_PROMPTS[prompt_version])

    def call_model(state: AgentState) -> dict:
        return {"messages": [llm.invoke([system, *state["messages"]])]}

    def route(state: AgentState) -> str:
        last = state["messages"][-1]
        return "tools" if isinstance(last, AIMessage) and last.tool_calls else END

    g = StateGraph(AgentState)
    g.add_node("agent", call_model)
    g.add_node("tools", ToolNode(tools))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route, {"tools": "tools", END: END})
    g.add_edge("tools", "agent")
    return g.compile()


def run_agent(task: str, model: str, prompt_version: str = "v1", max_steps: int = 8, effort: str | None = None) -> AgentOutput:
    env = Env()
    graph = build_graph(model, prompt_version, env, effort)
    t0 = time.perf_counter()
    hit_limit = False
    last: dict = {"messages": [HumanMessage(task)]}
    try:
        # Stream full state after every node so that, if the step budget is exhausted, the trajectory
        # up to that point is still available for scoring.
        for state in graph.stream(
            {"messages": [HumanMessage(task)]},
            config={"recursion_limit": 2 * max_steps + 1, "run_name": f"agent-{prompt_version}", "tags": [model]},
            stream_mode="values",
        ):
            last = state
    except GraphRecursionError:  # the agent looped past its step budget
        hit_limit = True
    msgs = last["messages"]
    latency = time.perf_counter() - t0
    calls, tin, tout = [], 0, 0
    for m in msgs:
        if isinstance(m, AIMessage):
            a, b = usage_of(m)
            tin, tout = tin + a, tout + b
            calls += [{"name": tc["name"], "args": tc["args"]} for tc in m.tool_calls]
    answer = text_of(msgs[-1]) if not hit_limit and msgs and isinstance(msgs[-1], AIMessage) else ""
    return AgentOutput(
        answer=answer.strip(),
        tool_calls=calls,
        final_state=env.state(),
        steps=len(calls),
        input_tokens=tin,
        output_tokens=tout,
        latency_s=latency,
        hit_step_limit=hit_limit,
    )


__all__ = ["run_agent", "AgentOutput", "ORDERS", "refund_for", "ToolMessage"]
