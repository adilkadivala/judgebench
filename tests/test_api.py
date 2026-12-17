import time

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client():
    from app.main import app

    return TestClient(app)


ADMIN = {"x-api-key": "admin-test"}
DEMO = {"x-api-key": "demo-test"}


def wait(client, run_id, timeout=30):
    t0 = time.time()
    while time.time() - t0 < timeout:
        r = client.get(f"/runs/{run_id}").json()
        if r["status"] in ("completed", "failed"):
            return r
        time.sleep(0.1)
    raise TimeoutError


def test_health_and_dashboard(client):
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/").status_code == 200
    assert client.get("/ui/online").status_code == 200
    assert client.get("/ui/calibration").status_code == 200


def test_write_endpoints_need_key(client):
    assert client.post("/runs", json={"dataset": "rag_golden", "variant": "rag-v1-haiku"}).status_code == 401
    assert client.post("/runs", json={"dataset": "rag_golden", "variant": "rag-v1-haiku"},
                       headers={"x-api-key": "wrong"}).status_code == 401
    assert client.post("/datasets", json={"name": "x", "items": []}).status_code == 401


def test_run_compare_and_gate_flow(client):
    a = client.post("/runs", json={"dataset": "rag_golden", "variant": "rag-v1-haiku"}, headers=ADMIN).json()
    ra = wait(client, a["id"])
    b = client.post("/runs", json={"dataset": "rag_golden", "variant": "rag-v2-haiku"}, headers=ADMIN).json()
    rb = wait(client, b["id"])
    assert ra["status"] == rb["status"] == "completed"
    assert len(rb["results"]) == 18 and "faithfulness" in rb["summary"]["metrics"]
    c = client.get(f"/compare?a={a['id']}&b={b['id']}").json()
    assert c["shared_items"] == 18 and "faithfulness" in c["metrics"] and "sut_cost_usd" in c["ops"]
    assert client.get(f"/ui/compare?a={a['id']}&b={b['id']}").status_code == 200
    assert client.get(f"/ui/runs/{b['id']}").status_code == 200
    g = client.get(f"/gate?candidate={b['id']}&baseline={a['id']}").json()
    assert g["status"] in ("pass", "fail")


def test_demo_key_caps_items_and_rate(client, monkeypatch):
    r = client.post("/runs", json={"dataset": "agent_golden", "variant": "agent-v2-haiku", "limit": 100}, headers=DEMO)
    assert r.status_code == 202 and r.json()["limit"] == 8
    wait(client, r.json()["id"])
    for _ in range(2):
        rr = client.post("/runs", json={"dataset": "agent_golden", "variant": "agent-v2-haiku"}, headers=DEMO)
        wait(client, rr.json()["id"])
    r = client.post("/runs", json={"dataset": "agent_golden", "variant": "agent-v2-haiku"}, headers=DEMO)
    assert r.status_code == 429


def test_kind_mismatch_and_unknown(client):
    assert client.post("/runs", json={"dataset": "agent_golden", "variant": "rag-v1-haiku"}, headers=ADMIN).status_code == 422
    assert client.post("/runs", json={"dataset": "nope", "variant": "rag-v1-haiku"}, headers=ADMIN).status_code == 404
    assert client.get("/runs/run_missing").status_code == 404


def test_spend_cap_blocks_runs(client, monkeypatch):
    from app import db

    db.record_spend("claude-sonnet-5-5", "test", 0, 0, 5.0)
    r = client.post("/runs", json={"dataset": "rag_golden", "variant": "rag-v1-haiku"}, headers=ADMIN)
    assert r.status_code == 503 and "spend cap" in r.json()["detail"]


def test_ask_trace_feedback_online(client, monkeypatch):
    from app.config import get_settings

    monkeypatch.setattr(get_settings(), "online_sample_rate", 1.0)
    r = client.post("/ask", json={"question": "How long are deleted files kept on Enterprise?"}).json()
    assert r["sampled"] and r["answer"]
    time.sleep(0.5)
    assert client.post("/feedback", json={"trace_id": r["trace_id"], "score": 1}).json()["ok"]
    assert client.post("/feedback", json={"trace_id": "nope", "score": 1}).status_code == 404
    o = client.get("/online").json()
    assert o["traces"] == 1 and o["feedback"]["thumbs_up"] == 1
    t = client.post("/traces", json={"input": "x", "tool_calls": [{"name": "a", "args": {}}] * 2, "force_sample": True},
                    headers=ADMIN).json()
    assert t["sampled"]


def test_ask_rate_limited(client, monkeypatch):
    codes = [client.post("/ask", json={"question": "What is the Team price?"}).status_code for _ in range(7)]
    assert codes[:5] == [200] * 5 and 429 in codes


def test_sampling_is_deterministic():
    from app.online import should_sample

    assert should_sample("tr_abc", 0.5) == should_sample("tr_abc", 0.5)
    assert sum(should_sample(f"t{i}", 0.25) for i in range(2000)) in range(400, 600)


def test_dataset_create_and_synth(client):
    r = client.post("/datasets", json={"name": "custom", "kind": "rag", "items": [{"id": "1", "question": "q"}]}, headers=DEMO)
    assert r.status_code == 201 and r.json()["version"] == 1
    r = client.post("/datasets", json={"name": "custom", "kind": "rag", "synthetic_n": 50}, headers=DEMO)
    assert r.status_code == 422  # le=40
    r = client.post("/datasets", json={"name": "custom", "kind": "rag", "synthetic_n": 3}, headers=DEMO)
    assert r.status_code == 201 and r.json()["version"] == 2 and r.json()["items"] == 3


def test_calibration_admin_only(client):
    assert client.post("/calibration", headers=DEMO).status_code == 403
