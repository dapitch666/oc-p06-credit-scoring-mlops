import numpy as np
import pytest

from oc_p06_credit_scoring_mlops.cost import business_cost
from oc_p06_credit_scoring_mlops.threshold import best_threshold


def test_finds_known_optimum():
    y = [0, 0, 0, 0, 1, 1]
    proba = [0.05, 0.1, 0.15, 0.2, 0.25, 0.9]
    threshold, cost = best_threshold(y, proba)
    # Refusing from 0.25 costs 0, and 0.5 would miss one default.
    assert 0.2 < threshold <= 0.25
    assert cost == 0.0


def test_threshold_is_not_half():
    y = [0, 0, 0, 1, 1, 1]
    proba = [0.01, 0.02, 0.03, 0.1, 0.2, 0.3]
    threshold, cost = best_threshold(y, proba)
    assert threshold < 0.1
    assert cost == 0.0


def test_ten_to_one_weighting_accepts_cost_of_false_positives():
    # Refusing the second good client is cheaper than accepting the default behind it.
    y = [0, 0, 1, 0]
    proba = [0.1, 0.4, 0.5, 0.6]
    threshold, cost = best_threshold(y, proba)
    assert threshold <= 0.5
    assert cost == pytest.approx(1 / 4)


def test_matches_brute_force():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    proba = np.round(rng.random(200), 1)
    threshold, cost = best_threshold(y, proba)
    brute = min(
        business_cost(y, (proba >= t).astype(int)) for t in np.unique(np.append(proba, 2.0))
    )
    assert cost == pytest.approx(brute)
    assert business_cost(y, (proba >= threshold).astype(int)) == pytest.approx(cost)


def test_ties_share_one_decision():
    y = [1, 0, 0, 0]
    threshold, cost = best_threshold(y, [0.3, 0.3, 0.3, 0.3])
    assert (np.array([0.3] * 4) >= threshold).sum() in (0, 4)
    assert cost == pytest.approx(min(10 / 4, 3 / 4))


def test_accept_everyone_can_be_optimal():
    # The only default has the lowest score, so refusing anyone only adds false positives.
    y = [0] * 11 + [1]
    proba = np.linspace(0.9, 0.1, 12)
    threshold, cost = best_threshold(y, proba)
    assert cost == pytest.approx(10 / 12)
    assert threshold > 0.9


def test_no_default_refuses_nobody():
    threshold, cost = best_threshold([0, 0, 0], [0.2, 0.5, 0.7])
    assert cost == 0.0
    assert threshold > 0.7


@pytest.mark.parametrize(
    ("y", "proba"),
    [([], []), ([1, 0], [0.5]), ([1, 0], [0.5, np.nan]), ([1, 2], [0.1, 0.2])],
)
def test_errors(y, proba):
    with pytest.raises(ValueError):
        best_threshold(y, proba)


def test_cost_curve_matches_business_cost():
    from oc_p06_credit_scoring_mlops.threshold import cost_curve

    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 150)
    proba = np.round(rng.random(150), 2)
    cuts = np.array([0.0, 0.25, 0.5, 0.5001, 0.9, 1.5])
    expected = [business_cost(y, (proba >= t).astype(int)) for t in cuts]
    assert cost_curve(y, proba, cuts) == pytest.approx(expected)


def test_cost_curve_minimum_is_the_best_threshold():
    from oc_p06_credit_scoring_mlops.threshold import cost_curve

    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 200)
    proba = rng.random(200)
    threshold, cost = best_threshold(y, proba)
    assert cost_curve(y, proba, [threshold])[0] == pytest.approx(cost)
    assert cost_curve(y, proba, np.linspace(0, 1, 101)).min() >= cost - 1e-12


def test_cost_curve_errors():
    from oc_p06_credit_scoring_mlops.threshold import cost_curve

    with pytest.raises(ValueError):
        cost_curve([1, 0], [0.5], [0.5])
    with pytest.raises(ValueError):
        cost_curve([1, 0], [0.5, np.nan], [0.5])
