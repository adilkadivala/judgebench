"""Optional LangSmith integration, off unless LANGSMITH_TRACING=true and LANGSMITH_API_KEY are set.

When on: LangChain/LangGraph runs (the systems under test) are traced automatically, judge calls are
traced through `wrap_anthropic`, run summaries are attached as feedback, and datasets can be pushed.
"""
from __future__ import annotations

import os

from app.config import get_settings


def enabled() -> bool:
    s = get_settings()
    return bool(s.langsmith_tracing and s.langsmith_api_key)


def configure() -> None:
    s = get_settings()
    if not enabled():
        os.environ.pop("LANGSMITH_TRACING", None)
        return
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_API_KEY"] = s.langsmith_api_key or ""
    os.environ["LANGSMITH_PROJECT"] = s.langsmith_project


def wrap_client(client):
    if not enabled():
        return client
    from langsmith.wrappers import wrap_anthropic

    return wrap_anthropic(client)


def push_dataset(name: str, items: list[dict], kind: str) -> str:
    """Mirror a golden dataset version into LangSmith (inputs/outputs split by kind)."""
    from langsmith import Client

    client = Client(api_key=get_settings().langsmith_api_key)
    ds = client.create_dataset(name, description=f"evals-platform {kind} dataset")
    examples = []
    for it in items:
        if kind == "rag":
            examples.append({"inputs": {"question": it["question"]},
                             "outputs": {"reference": it.get("reference", ""), "answerable": it.get("answerable", True)},
                             "metadata": {"id": it["id"]}})
        else:
            examples.append({"inputs": {"input": it["input"]},
                             "outputs": {"expected_tool_calls": it.get("expected_tool_calls", [])},
                             "metadata": {"id": it["id"]}})
    client.create_examples(dataset_id=ds.id, examples=examples)
    return str(ds.id)
