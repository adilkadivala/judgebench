"""Regression tests for the code-review fixes (CI env, gate on errors, golden-set protection,
write-once traces, run reservation, restart recovery, step-limit trajectory, ticket-id race)."""
import json
import threading
import time
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app import datasets, db, online
from app.runs import regression, runner

ADMIN = {"x-api-key": "admin-test"}
GATES = {"min_items": 3, "max_item_errors": 0, "max_judge_failures": 0,
         "rag": {"faithfulness": {"max_drop": 0.05}, "answer_relevancy": {"max_drop": 0.1, "blocking": False}}}


@pytest.fixture
def client():
    from app.main import app

    return TestClient(app)


def test_workflow_job_env_uses_only_allowed_contexts():
    wf = yaml.safe_load(Path(".github/workflows/evals.yml").read_text())
    for job in wf["jobs"].values():
        for value in (job.get("env") or {}).values():
            assert "runner." not in str(value), "runner context is not available in jobs.<id>.env"


def test_errored_items_count_as_zero_and_fail_the_gate(monkeypatch):
    real = runner.run_rag

    def flaky(question, *a, **k):
        if "refund" in question.lower():
            raise RuntimeError("SUT crashed")
        return real(question, *a, **k)

    monkeypatch.setattr(runner, "run_rag", flaky)
    run_id = runner.create_run("rag_golden", "rag-v2-haiku", metrics=["abstention_correct"], limit=6, background=False)
    run = runner.get_run(run_id, with_results=False)
    s = run["summary"]
    assert s["errors"] == 1
    m = s["metrics"]["abstention_correct"]
    assert m["n"] == 6 and m["mean"] <= 5 / 6  # the crashed item counts as 0, not as missing
    res = regression.check(regression.run_to_gate_input(run), None,
                           {"min_items": 3, "rag": {"abstention_correct": {"max_drop": 0.1}}}, "rag")
    assert res["exit_code"] == 1 and res["findings"][0]["metric"] == "item_errors"


def test_judge_failures_are_counted_and_gated(scripted):
    def boom(_):
        raise RuntimeError("refusal")

    scripted({"FaithfulnessVerdict": boom})
    run_id = runner.create_run("rag_golden", "rag-v2-haiku", metrics=["faithfulness"], limit=4, background=False)
    run = runner.get_run(run_id, with_results=False)
    m = run["summary"]["metrics"]["faithfulness"]
    assert m["judge_failures"] == 4 and m["n"] == 0
    res = regression.check(regression.run_to_gate_input(run), None,
                           {"min_items": 0, "rag": {"faithfulness": {}}}, "rag")
    assert res["exit_code"] == 1 and "judge failures" in res["findings"][0]["result"]


def _mk(f, f_n=10, r=0.8, r_n=10):
    return {"dataset_hash": "h", "metrics": {"faithfulness": {"mean": f, "n": f_n}, "answer_relevancy": {"mean": r, "n": r_n}}}


def test_low_n_nonblocking_metric_does_not_hide_blocking_regression():
    res = regression.check(_mk(0.7, r_n=1), _mk(0.9), GATES, "rag")
    assert res["status"] == "fail" and len(res["findings"]) == 2
    assert regression.check(_mk(0.9, r_n=1), _mk(0.9), GATES, "rag")["status"] == "pass"
    assert regression.check(_mk(0.9, f_n=1), _mk(0.9), GATES, "rag")["exit_code"] == 2


def test_golden_datasets_cannot_be_overwritten(client):
    with pytest.raises(ValueError, match="golden"):
        datasets.create("rag_golden", "rag", [{"id": "x", "question": "q"}])
    r = client.post("/datasets", json={"name": "rag_golden", "kind": "rag", "items": [{"id": "x", "question": "q"}]},
                    headers=ADMIN)
    assert r.status_code == 422 and datasets.latest_version("rag_golden") == 1


def test_run_form_sends_pinned_version(client):
    html = client.get("/").text
    assert 'value="rag_golden@1"' in html and "split('@')" in html


def test_trace_ids_are_write_once(client):
    body = {"trace_id": "tr_fixed", "question": "q", "answer": "a", "contexts": []}
    assert client.post("/traces", json=body, headers=ADMIN).status_code == 202
    assert client.post("/traces", json=body | {"answer": "tampered"}, headers=ADMIN).status_code == 409
    row = db.conn().execute("SELECT payload FROM traces WHERE id='tr_fixed'").fetchone()
    assert json.loads(row["payload"])["answer"] == "a"
    with pytest.raises(online.TraceExists):
        online.ingest({"question": "q", "answer": "b"}, "tr_fixed")


def test_queued_runs_count_against_the_limit(client, monkeypatch):
    gate = threading.Event()
    monkeypatch.setattr(runner, "_execute", lambda *a: (gate.wait(5), runner._release()))
    first = client.post("/runs", json={"dataset": "agent_golden", "variant": "agent-v2-haiku"}, headers=ADMIN)
    assert first.status_code == 202 and runner.active_runs() == 1
    second = client.post("/runs", json={"dataset": "agent_golden", "variant": "agent-v2-haiku"}, headers=ADMIN)
    assert second.status_code == 429
    gate.set()
    for _ in range(50):
        if runner.active_runs() == 0:
            break
        time.sleep(0.05)
    assert runner.active_runs() == 0


def test_failed_validation_releases_the_reservation():
    with pytest.raises(FileNotFoundError):
        runner.create_run("nope", "rag-v1-haiku")
    assert runner.active_runs() == 0


def test_restart_marks_interrupted_runs_failed():
    with db.tx() as c:
        for rid, st in (("run_a", "running"), ("run_b", "queued"), ("run_c", "completed")):
            c.execute("INSERT INTO runs (id, created_at, status, kind, dataset, dataset_version, dataset_hash, variant,"
                      " config) VALUES (?,?,?,?,?,?,?,?,?)", (rid, time.time(), st, "rag", "rag_golden", 1, "h", "v", "{}"))
    assert runner.recover_interrupted() == 2
    statuses = dict(db.conn().execute("SELECT id, status FROM runs").fetchall())
    assert statuses == {"run_a": "failed", "run_b": "failed", "run_c": "completed"}


def test_step_limit_keeps_trajectory(monkeypatch):
    from app.sut import agent
    from app.sut.models import HeuristicFakeChat

    class Looper(HeuristicFakeChat):
        def _agent_step(self, messages):
            n = sum(1 for m in messages if m.type == "tool")
            return AIMessage(content="", tool_calls=[{"name": "search_docs", "args": {"query": f"q{n}"}, "id": f"c{n}"}])

    monkeypatch.setattr(agent, "chat_model", lambda *a, **k: Looper())
    out = agent.run_agent("loop forever", "claude-haiku-5-5", max_steps=3)
    assert out.hit_step_limit and out.steps >= 3 and out.answer == ""
    assert all(c["name"] == "search_docs" for c in out.tool_calls)


def test_parallel_ticket_ids_are_unique():
    from app.sut.agent import Env, make_tools

    env = Env()
    create = {t.name: t for t in make_tools(env)}["create_ticket"]
    threads = [threading.Thread(target=create.invoke, args=({"summary": f"s{i}", "priority": "P3"},)) for i in range(30)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    ids = [t["id"] for t in env.tickets]
    assert len(ids) == 30 and len(set(ids)) == 30
