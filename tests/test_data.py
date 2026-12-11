from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from oc_p06_credit_scoring_mlops import config
from oc_p06_credit_scoring_mlops.data import downcast, read_table


@pytest.fixture
def raw_tables(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(config.DATA_DIR_ENV, str(tmp_path))
    (tmp_path / "raw").mkdir()
    pd.DataFrame(
        {
            "SK_ID_CURR": [100, 100, 200, 300],
            "SK_ID_BUREAU": [1, 2, 3, 4],
            "AMT": [10.5, np.nan, 30.0, 40.0],
            "STATUS": ["Active", "Closed", None, "Active"],
        }
    ).to_csv(tmp_path / "raw" / "bureau.csv", index=False)


def test_downcast_integers_use_smallest_type() -> None:
    df = downcast(pd.DataFrame({"a": [0, 1], "b": [0, 1000], "c": [0, 100_000]}))
    assert df.dtypes.astype(str).to_dict() == {"a": "int8", "b": "int16", "c": "int32"}


def test_downcast_floats_to_float32_never_float16() -> None:
    df = pd.DataFrame(
        {"a": [0.5, 1.0], "b": [0.5, np.nan], "c": np.array([0.5, 1.0], dtype="float16")}
    )
    assert (downcast(df).dtypes == "float32").all()


def test_downcast_text_to_category_keeps_missing() -> None:
    result = downcast(pd.DataFrame({"a": ["x", None, "y"]}))["a"]
    assert isinstance(result.dtype, pd.CategoricalDtype)
    assert result.isna().tolist() == [False, True, False]
    assert result.cat.categories.tolist() == ["x", "y"]


def test_downcast_leaves_bool_and_input_unchanged() -> None:
    df = pd.DataFrame({"flag": [True, False], "n": [1, 2]})
    assert downcast(df)["flag"].dtype == bool
    assert df["n"].dtype == "int64"


@pytest.mark.usefixtures("raw_tables")
def test_read_table_returns_requested_columns_in_order_and_downcast() -> None:
    df = read_table("bureau", ["STATUS", "AMT", "SK_ID_CURR"])
    assert df.columns.tolist() == ["STATUS", "AMT", "SK_ID_CURR"]
    assert df.dtypes.astype(str).to_dict() == {
        "STATUS": "category",
        "AMT": "float32",
        "SK_ID_CURR": "int16",
    }
    assert len(df) == 4


@pytest.mark.usefixtures("raw_tables")
def test_read_table_filters_clients() -> None:
    df = read_table("bureau", ["SK_ID_CURR", "SK_ID_BUREAU"], ids=pd.Index([100, 300]))
    assert df["SK_ID_BUREAU"].tolist() == [1, 2, 4]
    assert df.index.tolist() == [0, 1, 2]


@pytest.mark.usefixtures("raw_tables")
def test_read_table_filters_without_returning_the_id_column() -> None:
    df = read_table("bureau", ["SK_ID_BUREAU"], ids=pd.Index([200]))
    assert df.columns.tolist() == ["SK_ID_BUREAU"]
    assert df["SK_ID_BUREAU"].tolist() == [3]


@pytest.mark.usefixtures("raw_tables")
def test_read_table_filters_on_another_id_column() -> None:
    df = read_table("bureau", ["AMT"], ids=pd.Index([3, 4]), id_column="SK_ID_BUREAU")
    assert df["AMT"].tolist() == [30.0, 40.0]


@pytest.mark.usefixtures("raw_tables")
def test_read_table_unknown_column_raises() -> None:
    with pytest.raises(KeyError, match="UNKNOWN"):
        read_table("bureau", ["UNKNOWN"])


@pytest.mark.usefixtures("raw_tables")
def test_read_table_missing_file_raises() -> None:
    with pytest.raises(FileNotFoundError):
        read_table("previous_application", ["SK_ID_CURR"])
