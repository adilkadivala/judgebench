import math

from app.metrics import stats
from app.metrics.rag import average_precision


def test_cohen_kappa_perfect_and_chance():
    assert stats.cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    # Classic example: po=0.7, pe=0.5 -> kappa=0.4
    a = [1] * 5 + [0] * 5
    b = [1, 1, 1, 1, 0, 0, 0, 0, 0, 1]
    assert math.isclose(stats.cohen_kappa(a, b), 0.6, abs_tol=1e-9)


def test_quadratic_kappa_penalises_far_disagreement_more():
    h = [1, 2, 3, 4, 5]
    near = [2, 2, 3, 4, 5]
    far = [5, 2, 3, 4, 5]
    assert stats.cohen_kappa(h, near, "quadratic", range(1, 6)) > stats.cohen_kappa(h, far, "quadratic", range(1, 6))


def test_spearman_handles_ties_and_monotonic():
    assert math.isclose(stats.spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
    assert math.isclose(stats.spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)
    assert -1 <= stats.spearman([1, 1, 2, 3], [2, 1, 2, 3]) <= 1


def test_average_precision_rank_weighted():
    assert average_precision([True, False, False]) == 1.0
    assert math.isclose(average_precision([False, True]), 0.5)
    assert math.isclose(average_precision([True, False, True]), (1 + 2 / 3) / 2)
    assert average_precision([False, False]) == 0.0


def test_bootstrap_ci_contains_mean_and_paired_detects_shift():
    xs = [0.2, 0.4, 0.6, 0.8, 1.0] * 4
    lo, hi = stats.bootstrap_ci(xs)
    assert lo <= stats.mean(xs) <= hi
    a = [0.5] * 20
    b = [0.8] * 20
    r = stats.paired_bootstrap(a, b)
    assert math.isclose(r["delta"], 0.3) and r["p_value"] < 0.05
    same = stats.paired_bootstrap([0.1, 0.9, 0.5, 0.4], [0.9, 0.1, 0.4, 0.5])
    assert same["p_value"] > 0.05


def test_wilson_bounds():
    lo, hi = stats.wilson(8, 10)
    assert 0 < lo < 0.8 < hi < 1
