import pytest

from app import datasets
from app.runs import regression

GATES = {"min_items": 3, "rag": {"faithfulness": {"max_drop": 0.05, "min": 0.7},
                                 "answer_relevancy": {"max_drop": 0.1, "blocking": False}}}


def mk(f, r, h="h1", n=10):
    return {"dataset_hash": h, "metrics": {"faithfulness": {"mean": f, "n": n}, "answer_relevancy": {"mean": r, "n": n}}}


def test_gate_pass_fail_nonblocking_and_incomparable():
    assert regression.check(mk(0.9, 0.8), mk(0.92, 0.8), GATES, "rag")["exit_code"] == 0
    r = regression.check(mk(0.80, 0.8), mk(0.9, 0.8), GATES, "rag")
    assert r["exit_code"] == 1 and "dropped" in r["findings"][0]["result"]
    assert regression.check(mk(0.65, 0.8), None, GATES, "rag")["exit_code"] == 1  # floor
    r = regression.check(mk(0.9, 0.5), mk(0.9, 0.8), GATES, "rag")
    assert r["exit_code"] == 0 and r["findings"][1]["blocking"] is False
    assert regression.check(mk(0.9, 0.8, h="h2"), mk(0.9, 0.8), GATES, "rag")["exit_code"] == 2
    assert regression.check(mk(0.9, 0.8, n=2), mk(0.9, 0.8), GATES, "rag")["exit_code"] == 2


def test_repo_gate_file_parses():
    g = regression.load_gates()
    assert "faithfulness" in g["rag"] and "task_completion" in g["agent"]


def test_dataset_versioning_and_hash():
    items = [{"id": "x1", "question": "q?", "reference": "r"}]
    m1 = datasets.create("mine", "rag", items)
    m2 = datasets.create("mine", "rag", items + [{"id": "x2", "question": "q2?"}])
    assert (m1["version"], m2["version"]) == (1, 2) and m1["hash"] != m2["hash"]
    loaded, v, h = datasets.load("mine", 1)
    assert v == 1 and h == m1["hash"] and loaded[0]["kind"] == "rag"
    assert datasets.load("mine")[1] == 2


def test_dataset_validation():
    with pytest.raises(ValueError):
        datasets.create("bad name!", "rag", [{"id": "1", "question": "q"}])
    with pytest.raises(ValueError):
        datasets.create("dup", "rag", [{"id": "1", "question": "q"}, {"id": "1", "question": "q"}])
    with pytest.raises(ValueError):
        datasets.create("agentx", "agent", [{"id": "1", "question": "q"}])


def test_golden_sets_present():
    names = {d["name"] for d in datasets.list_datasets()}
    assert {"rag_golden", "agent_golden"} <= names


def test_synthetic_generation_fake():
    items = datasets.synthesize(3)
    assert len(items) == 3 and all(i["synthetic"] for i in items)
