import math

import pytest

from app.llm import JudgeError
from app.metrics import geval


def verdict(scores):
    return {"criteria": [{"key": k, "evidence": "q", "reasoning": "r", "score": v} for k, v in scores.items()]}


def test_overall_is_weighted_in_code(scripted):
    j = scripted({"GEvalVerdict": verdict({"correctness": 5, "completeness": 3, "groundedness": 5, "clarity": 1})})
    score, d = geval.geval("q", "a", ["c"], "ref")
    assert math.isclose(score, 0.4 * 5 + 0.25 * 3 + 0.25 * 5 + 0.1 * 1)
    assert j.calls[0]["model"] == "claude-sonnet-5-5"
    assert "<candidate>\na\n</candidate>" in j.calls[0]["user"]
    assert geval.normalized(5) == 1.0 and geval.normalized(1) == 0.0


def test_scores_are_clamped_and_self_consistency_averages(scripted):
    seq = iter([verdict({"correctness": 9, "completeness": 5, "groundedness": 5, "clarity": 5}),
                verdict({"correctness": 3, "completeness": 5, "groundedness": 5, "clarity": 5})])
    scripted({"GEvalVerdict": lambda _: next(seq)})
    _, d = geval.geval("q", "a", [], "ref", n=2)
    assert d["per_criterion"]["correctness"] == 4.0 and d["samples"] == 2


def test_missing_criterion_fails_closed(scripted):
    scripted({"GEvalVerdict": verdict({"correctness": 5})})
    with pytest.raises(JudgeError):
        geval.geval("q", "a", [], "ref")


def test_agreement_report():
    human = [5, 5, 1, 1, 3, 4]
    judge = [5, 4, 1, 2, 4, 4]
    rep = geval.agreement(human, judge, threshold=3.5)
    assert rep["n"] == 6
    assert rep["false_pass_rate"] == 1 / 3  # item with human 3 judged 4
    assert rep["false_fail_rate"] == 0
    assert 0 < rep["kappa_pass_fail"] < 1 and rep["spearman"] > 0.8


def test_calibrate_with_mock_judge_matching_humans(scripted):
    labels = {r["question"] + r["answer"]: r["human_score"] for r in geval.load_human_labels()}

    def respond(user):
        q = user.split("### Question\n", 1)[1].split("\n### Context", 1)[0]
        a = user.split("<candidate>\n", 1)[1].split("\n</candidate>", 1)[0]
        s = labels[q + a]
        return verdict({"correctness": s, "completeness": s, "groundedness": s, "clarity": s})

    scripted({"GEvalVerdict": respond})
    rep = geval.calibrate()
    assert rep["agreement"]["kappa_pass_fail"] == 1.0 and rep["deployable"]
    assert len(rep["rows"]) == len(labels)
