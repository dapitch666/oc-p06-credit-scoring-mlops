import pytest

from oc_p06_credit_scoring_mlops.cost import business_cost


def test_values():
    assert business_cost([1, 0, 0, 1], [0, 1, 0, 1]) == pytest.approx((10 + 1) / 4)
    assert business_cost([1, 0], [1, 0]) == 0.0
    assert business_cost([1, 1], [0, 0]) == pytest.approx(10.0)
    assert business_cost([0, 0], [1, 1]) == pytest.approx(1.0)


def test_cost_per_application_does_not_depend_on_size():
    small = business_cost([1, 0, 0, 1], [0, 1, 0, 1])
    large = business_cost([1, 0, 0, 1] * 5, [0, 1, 0, 1] * 5)
    assert small == pytest.approx(large)


def test_custom_weights():
    assert business_cost([1, 0], [0, 1], fn_weight=3, fp_weight=2) == pytest.approx(2.5)


@pytest.mark.parametrize(
    ("y_true", "y_pred"),
    [([1, 0], [1]), ([], []), ([1, 2], [1, 0]), ([1, 0], [0.5, 0])],
)
def test_errors(y_true, y_pred):
    with pytest.raises(ValueError):
        business_cost(y_true, y_pred)
