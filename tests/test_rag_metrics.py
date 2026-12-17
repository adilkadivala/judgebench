import math

import pytest

from app.llm import CallMeter
from app.metrics import rag

CTX = ["Monthly Team subscriptions can be refunded in full within 14 days.", "Overage is never refundable."]


def test_faithfulness_counts_supported_claims(scripted):
    j = scripted({"FaithfulnessVerdict": {"claims": [
        {"claim": "Refunds within 14 days", "reasoning": "p1", "supported": True, "passage": 1},
        {"claim": "Refunds go to a gift card", "reasoning": "absent", "supported": False, "passage": None},
    ]}})
    score, d = rag.faithfulness("q", "a. b.", CTX, CallMeter())
    assert score == 0.5
    assert d["unsupported"] == ["Refunds go to a gift card"]
    assert j.calls[0]["purpose"] == "faithfulness" and "[1] Monthly" in j.calls[0]["user"]


def test_faithfulness_abstention_has_no_claims(scripted):
    scripted({"FaithfulnessVerdict": {"claims": []}})
    score, d = rag.faithfulness("q", "I don't know based on the provided documents.", CTX)
    assert score == 1.0 and "abstention" in d["note"]


def test_answer_relevancy_zeroed_when_noncommittal(scripted):
    scripted({"GeneratedQuestions": {"questions": ["How long is the refund window?"], "noncommittal": True}})
    score, _ = rag.answer_relevancy("How long is the refund window?", "Not sure.")
    assert score == 0.0


def test_answer_relevancy_similarity(scripted):
    scripted({"GeneratedQuestions": {"questions": ["How long is the refund window?"] * 3, "noncommittal": False}})
    score, d = rag.answer_relevancy("How long is the refund window?", "14 days.")
    assert math.isclose(score, 1.0, abs_tol=1e-6)


def test_context_precision_uses_rank_weighted_ap(scripted):
    scripted({"ContextVerdicts": {"verdicts": [
        {"index": 1, "reasoning": "", "relevant": False},
        {"index": 2, "reasoning": "", "relevant": True},
    ]}})
    score, d = rag.context_precision("q", "ref", CTX)
    assert score == 0.5 and d["relevance"] == [False, True]


def test_context_recall_and_unanswerable(scripted):
    scripted({"RecallVerdict": {"claims": [{"claim": "a", "attributed": True}, {"claim": "b", "attributed": False},
                                           {"claim": "c", "attributed": True}, {"claim": "d", "attributed": True}]}})
    score, _ = rag.context_recall("q", "ref", CTX)
    assert score == 0.75
    assert rag.context_recall("q", "", CTX)[0] is None


@pytest.mark.parametrize("answer,answerable,expected", [
    ("I don't know based on the provided documents.", False, 1.0),
    ("I don't know based on the provided documents.", True, 0.0),
    ("14 days.", True, 1.0),
    ("14 days.", False, 0.0),
])
def test_abstention(answer, answerable, expected):
    assert rag.abstention_correct(answer, answerable) == expected


def test_judge_failure_is_recorded_not_scored(scripted):
    from app.runs.runner import score_rag_item

    def boom(_):
        raise RuntimeError("refusal")

    scripted({"FaithfulnessVerdict": boom})
    scores, details = score_rag_item({"question": "q", "reference": "r"}, "a", CTX, ["faithfulness"], CallMeter())
    assert scores["faithfulness"] is None and "refusal" in details["faithfulness"]["error"]
