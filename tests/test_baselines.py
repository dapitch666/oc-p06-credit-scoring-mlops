import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from oc_p06_credit_scoring_mlops.baselines import BusinessRule, make_dummy


def applications(score, instal=np.nan, pos=np.nan, bureau=np.nan) -> pd.DataFrame:
    score = np.atleast_1d(np.asarray(score, dtype=float))
    return pd.DataFrame(
        {
            "EXT_SOURCE_MEAN": score,
            "INSTAL_RECENT_LATE_SHARE": np.broadcast_to(instal, score.shape).astype(float),
            "POS_RECENT_LATE_SHARE": np.broadcast_to(pos, score.shape).astype(float),
            "BUREAU_ACTIVE_CREDIT_DAY_OVERDUE_MAX": np.broadcast_to(bureau, score.shape).astype(
                float
            ),
        }
    )


def training_frame() -> tuple[pd.DataFrame, pd.Series]:
    # Clean clients default below a score of 0.3 and clients with an incident below 0.6.
    clean = applications(np.r_[np.full(5, 0.2), np.linspace(0.5, 0.9, 15)])
    incident = applications(np.r_[np.full(5, 0.5), np.linspace(0.7, 0.9, 15)], instal=0.5)
    X = pd.concat([clean, incident], ignore_index=True)
    y = pd.Series(np.r_[np.r_[np.ones(5), np.zeros(15)], np.r_[np.ones(5), np.zeros(15)]])
    return X, y.astype(int)


def refused(model: BusinessRule, X: pd.DataFrame) -> list[int]:
    return model.predict_proba(X)[:, 1].astype(int).tolist()


def test_learns_one_threshold_per_group():
    model = BusinessRule().fit(*training_frame())
    assert 0.2 <= model.clean_threshold_ < 0.5
    assert 0.5 <= model.incident_threshold_ < 0.7
    assert model.incident_threshold_ > model.clean_threshold_


def test_incident_clients_are_refused_on_a_stricter_score():
    model = BusinessRule().fit(*training_frame())
    scores = [0.4, 0.4]
    assert refused(model, applications(scores)) == [0, 0]
    assert refused(model, applications([0.4], instal=0.2)) == [1]


@pytest.mark.parametrize(
    "incident",
    [{"instal": 0.1}, {"pos": 0.3}, {"bureau": 5.0}],
)
def test_each_incident_column_counts(incident):
    model = BusinessRule().fit(*training_frame())
    assert refused(model, applications([0.4], **incident)) == [1]


def test_no_incident_when_values_are_zero_or_missing():
    model = BusinessRule().fit(*training_frame())
    zeros = applications([0.4], instal=0.0, pos=0.0, bureau=0.0)
    assert refused(model, zeros) == [0]
    assert refused(model, applications([0.4])) == [0]


def test_missing_score_is_never_refused():
    model = BusinessRule().fit(*training_frame())
    X = applications([np.nan, np.nan], instal=[0.0, 0.9])
    assert refused(model, X) == [0, 0]


def test_rows_without_score_do_not_move_the_threshold():
    X, y = training_frame()
    extra = applications([np.nan] * 10)
    padded = BusinessRule().fit(
        pd.concat([X, extra], ignore_index=True),
        pd.concat([y, pd.Series([1] * 10)], ignore_index=True),
    )
    plain = BusinessRule().fit(X, y)
    assert padded.clean_threshold_ == plain.clean_threshold_
    assert padded.incident_threshold_ == plain.incident_threshold_


def test_a_group_without_scores_raises():
    X = applications([0.2, 0.8, 0.3])
    with pytest.raises(ValueError, match="no row with an external score"):
        BusinessRule().fit(X, pd.Series([1, 0, 0]))


def test_probabilities_are_binary():
    model = BusinessRule().fit(*training_frame())
    proba = model.predict_proba(applications([0.1, 0.9]))
    assert proba.tolist() == [[0.0, 1.0], [1.0, 0.0]]


def test_predict_before_fit_raises():
    with pytest.raises(NotFittedError):
        BusinessRule().predict_proba(applications([0.3]))


def test_dummy_predicts_the_prior():
    model = make_dummy().fit(pd.DataFrame({"a": range(4)}), [0, 0, 0, 1])
    assert model.predict_proba(pd.DataFrame({"a": [0]}))[0, 1] == pytest.approx(0.25)
