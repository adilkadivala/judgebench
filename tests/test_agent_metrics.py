from types import SimpleNamespace

from app.metrics import agent as am


def test_tool_call_scores_args_and_extras():
    exp = [{"name": "get_order", "args": {"order_id": "ORD-1"}}, {"name": "calculate_refund", "args": {"order_id": "ORD-1"}}]
    act = [{"name": "get_order", "args": {"order_id": "ord-1 "}}, {"name": "calculate_refund", "args": {"order_id": "ORD-2"}},
           {"name": "search_docs", "args": {"query": "x"}}]
    s = am.tool_call_scores(exp, act)
    assert s["recall"] == 0.5 and round(s["precision"], 3) == 0.333
    assert s["arg_accuracy"] == 0.5
    assert round(s["name_f1"], 3) == 0.8


def test_wildcard_args():
    assert am.args_match({"summary": "*", "priority": "P1"}, {"summary": "anything", "priority": "p1"})
    assert not am.args_match({"summary": "*"}, {"priority": "P1"})


def test_trajectory_modes():
    exp = ["get_order", "calculate_refund"]
    assert am.trajectory_match(exp, exp, "strict") == 1
    assert am.trajectory_match(exp, exp[::-1], "strict") == 0
    assert am.trajectory_match(exp, exp[::-1], "unordered") == 1
    assert am.trajectory_match(exp, ["get_order"], "subset") == 1
    assert am.trajectory_match(exp, ["get_order"], "superset") == 0
    assert am.trajectory_match(exp, exp + ["search_docs"], "superset") == 1
    assert am.trajectory_match(exp, exp + ["search_docs"], "subset") == 0
    assert am.lcs_similarity(exp, ["get_order", "x", "calculate_refund"]) == 0.8


def _out(calls, state, answer="", steps=None, limit=False):
    return SimpleNamespace(tool_calls=calls, final_state=state, answer=answer, steps=len(calls) if steps is None else steps,
                           hit_step_limit=limit)


def test_task_completion_state_and_veto(scripted):
    item = {"input": "refund ORD-1", "expected_state": {"refunds": [{"order_id": "ORD-1", "amount": 120}], "tickets": 0},
            "answer_must_contain": ["120"], "forbidden_tools": ["create_ticket"]}
    ok, _ = am.task_completion(item, "You get $120.", [{"name": "get_order"}],
                               {"refunds": [{"order_id": "ORD-1", "amount": 120.0}], "tickets": []})
    assert ok == 1.0
    bad, d = am.task_completion(item, "You get $120.", [{"name": "create_ticket"}], {"refunds": [], "tickets": []})
    assert bad == 0.0 and d["vetoed_by_forbidden_tools"] == ["create_ticket"]
    miss, d = am.task_completion(item, "Refunded.", [], {"refunds": [{"order_id": "ORD-1", "amount": 120.0}], "tickets": []})
    assert miss == 0.0 and d["answer_missing"] == ["120"]


def test_task_completion_uses_judge_for_outcome(scripted):
    j = scripted({"CompletionVerdict": {"reasoning": "explained order form", "completed": True}})
    ok, d = am.task_completion({"input": "x", "expected_outcome": "explains order form"}, "ans", [], {})
    assert ok == 1.0 and j.calls[0]["purpose"] == "task_completion"


def test_score_agent_item_efficiency_and_step_limit(scripted):
    item = {"expected_tool_calls": [{"name": "search_docs", "args": {"query": "*"}}], "optimal_steps": 1}
    calls = [{"name": "search_docs", "args": {"query": "a"}}, {"name": "search_docs", "args": {"query": "b"}}]
    s, _ = am.score_agent_item(item, _out(calls, {}))
    assert s["step_efficiency"] == 0.5 and s["step_count"] == 2 and s["trajectory_match"] == 0
    s, _ = am.score_agent_item(item, _out(calls[:1], {}, limit=True))
    assert s["task_completion"] == 0.0 and s["step_efficiency"] == 0.0
