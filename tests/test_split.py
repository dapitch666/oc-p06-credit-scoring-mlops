import numpy as np
import pandas as pd
import pytest

from oc_p06_credit_scoring_mlops.split import assign_holdout

# These ids are hard-coded on purpose: the test must fail if scikit-learn changes its
# shuffling, because the holdout set would silently stop being the same clients.
HOLDOUT_IDS = [
    1000,
    1007,
    1011,
    1012,
    1024,
    1030,
    1031,
    1033,
    1039,
    1047,
    1061,
    1062,
    1069,
    1070,
    1073,
    1081,
    1084,
    1087,
    1092,
    1093,
]


@pytest.fixture
def clients() -> pd.DataFrame:
    return pd.DataFrame(
        {"SK_ID_CURR": range(1000, 1100), "TARGET": [1] * 10 + [0] * 90},
        index=range(500, 600),
    )


def test_holdout_share_and_stratification(clients: pd.DataFrame) -> None:
    holdout = assign_holdout(clients["SK_ID_CURR"], clients["TARGET"])
    assert holdout.dtype == bool
    assert holdout.name == "IS_HOLDOUT"
    assert holdout.sum() == 20
    assert clients.loc[holdout, "TARGET"].sum() == 2


def test_same_split_on_every_run(clients: pd.DataFrame) -> None:
    first = assign_holdout(clients["SK_ID_CURR"], clients["TARGET"])
    second = assign_holdout(clients["SK_ID_CURR"], clients["TARGET"])
    pd.testing.assert_series_equal(first, second)
    assert clients.loc[first, "SK_ID_CURR"].tolist() == HOLDOUT_IDS


def test_row_order_does_not_change_the_split(clients: pd.DataFrame) -> None:
    shuffled = clients.sample(frac=1, random_state=0)
    holdout = assign_holdout(shuffled["SK_ID_CURR"], shuffled["TARGET"])
    assert holdout.index.equals(shuffled.index)
    assert sorted(shuffled.loc[holdout, "SK_ID_CURR"]) == HOLDOUT_IDS


def test_duplicate_ids_raise(clients: pd.DataFrame) -> None:
    clients.loc[501, "SK_ID_CURR"] = 1000
    with pytest.raises(ValueError, match="duplicates"):
        assign_holdout(clients["SK_ID_CURR"], clients["TARGET"])


def test_missing_target_raises(clients: pd.DataFrame) -> None:
    clients["TARGET"] = clients["TARGET"].astype("float32")
    clients.loc[500, "TARGET"] = np.nan
    with pytest.raises(ValueError, match="missing"):
        assign_holdout(clients["SK_ID_CURR"], clients["TARGET"])


def test_misaligned_inputs_raise(clients: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="index"):
        assign_holdout(clients["SK_ID_CURR"], clients["TARGET"].iloc[1:])
