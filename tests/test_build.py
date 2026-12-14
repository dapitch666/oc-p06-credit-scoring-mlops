from pathlib import Path

import pandas as pd
import pytest

from oc_p06_credit_scoring_mlops import config
from oc_p06_credit_scoring_mlops.build import (
    BUILDERS,
    HISTORY_FLAGS,
    RECORD_COUNTS,
    build_dataset,
    build_table,
    join_features,
)
from oc_p06_credit_scoring_mlops.features import (
    APPLICATION_COLUMNS,
    BUREAU_BALANCE_COLUMNS,
    BUREAU_COLUMNS,
    CREDIT_CARD_COLUMNS,
    INSTALLMENT_COLUMNS,
    POS_CASH_COLUMNS,
    PREVIOUS_COLUMNS,
)

TRAIN_IDS = list(range(1000, 1100))
TEST_IDS = list(range(2000, 2005))
# One train client and one test client have a history in every table.
HISTORY_IDS = [1000, 2000]


def raw_frame(columns: tuple[str, ...], ids: list[int], **values: object) -> pd.DataFrame:
    """Build rows of ones, one per id, with the given values."""
    data = {column: [1] * len(ids) for column in columns}
    if "SK_ID_CURR" in data:
        data["SK_ID_CURR"] = ids
    return pd.DataFrame(data).assign(**values)


# These columns are recoded as categories, which Parquet keeps only for text.
TEXT_VALUES = {"CODE_GENDER": "F", "ORGANIZATION_TYPE": "School"}


def write_raw(folder: Path, default_ids: list[int]) -> None:
    train = raw_frame(APPLICATION_COLUMNS, TRAIN_IDS, NAME_FAMILY_STATUS="Married", **TEXT_VALUES)
    train["TARGET"] = train["SK_ID_CURR"].isin(default_ids).astype(int)
    columns = tuple(column for column in APPLICATION_COLUMNS if column != "TARGET")
    test = raw_frame(columns, TEST_IDS, NAME_FAMILY_STATUS="Widow", **TEXT_VALUES)
    loans = [1, 2]
    tables = {
        "application_train": train,
        "application_test": test,
        "bureau": raw_frame(
            BUREAU_COLUMNS,
            HISTORY_IDS,
            SK_ID_BUREAU=loans,
            CREDIT_ACTIVE="Active",
            DAYS_CREDIT_UPDATE=-1,
        ),
        "bureau_balance": raw_frame(BUREAU_BALANCE_COLUMNS, loans, SK_ID_BUREAU=loans, STATUS="0"),
        "previous_application": raw_frame(
            PREVIOUS_COLUMNS, HISTORY_IDS, NAME_CONTRACT_STATUS="Approved"
        ),
        "POS_CASH_balance": raw_frame(
            POS_CASH_COLUMNS, HISTORY_IDS, SK_ID_PREV=loans, NAME_CONTRACT_STATUS="Active"
        ),
        "installments_payments": raw_frame(INSTALLMENT_COLUMNS, HISTORY_IDS, SK_ID_PREV=loans),
        "credit_card_balance": raw_frame(
            CREDIT_CARD_COLUMNS, HISTORY_IDS, SK_ID_PREV=loans, NAME_CONTRACT_STATUS="Active"
        ),
    }
    (folder / "raw").mkdir(exist_ok=True)
    for name, table in tables.items():
        table.to_csv(folder / "raw" / f"{name}.csv", index=False)


@pytest.fixture
def data_folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setenv(config.DATA_DIR_ENV, str(tmp_path))
    write_raw(tmp_path, default_ids=TRAIN_IDS[:10])
    return tmp_path


@pytest.fixture
def applications() -> pd.DataFrame:
    return pd.DataFrame({"SK_ID_CURR": [3, 1, 2], "AMT_CREDIT": [30.0, 10.0, 20.0]})


def client_table(ids: list[int], **columns: list) -> pd.DataFrame:
    return pd.DataFrame(columns, index=pd.Index(ids, name="SK_ID_CURR"))


def test_join_keeps_every_application_once_and_fills_only_flags_and_counts(
    applications: pd.DataFrame,
) -> None:
    table = client_table(
        [1, 9], POS_HAS_HISTORY=[1, 1], POS_RECORD_COUNT=[4, 5], POS_DPD_MAX=[2.0, 3.0]
    )
    result = join_features(applications, [table])
    assert result["SK_ID_CURR"].tolist() == [3, 1, 2]
    assert result["AMT_CREDIT"].tolist() == [30, 10, 20]
    assert result["POS_HAS_HISTORY"].tolist() == [0, 1, 0]
    assert result["POS_RECORD_COUNT"].tolist() == [0, 4, 0]
    assert result["POS_DPD_MAX"].isna().tolist() == [True, False, True]
    assert result["POS_HAS_HISTORY"].dtype == "int8"
    assert result["POS_DPD_MAX"].dtype == "float32"


@pytest.mark.parametrize(
    ("table", "message"),
    [
        (client_table([1], AMT_CREDIT=[5.0]), "both sides"),
        (client_table([1, 1], OTHER=[5.0, 6.0]), "duplicate"),
    ],
)
def test_join_rejects_repeated_columns_and_clients(
    applications: pd.DataFrame, table: pd.DataFrame, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        join_features(applications, [table])


def test_train_and_test_share_columns_and_types(data_folder: Path) -> None:
    train, test = build_dataset()
    assert train["SK_ID_CURR"].tolist() == TRAIN_IDS
    assert test["SK_ID_CURR"].tolist() == TEST_IDS
    features = train.drop(columns=["TARGET", "IS_HOLDOUT"])
    assert list(features.columns) == list(test.columns)
    pd.testing.assert_series_equal(features.dtypes, test.dtypes)
    assert not any(column.endswith(("_x", "_y")) for column in train)
    assert train.columns.is_unique
    for table, clients in ((train, 1000), (test, 2000)):
        has_history = table["SK_ID_CURR"] == clients
        assert (table[list(HISTORY_FLAGS)].eq(has_history, axis=0)).all().all()
        assert (table.loc[~has_history, list(RECORD_COUNTS)] == 0).all().all()


def test_holdout_is_stratified_and_the_same_on_rerun(data_folder: Path) -> None:
    first, _ = build_dataset()
    second, _ = build_dataset()
    assert first["IS_HOLDOUT"].mean() == pytest.approx(0.2)
    assert first.loc[first["IS_HOLDOUT"], "TARGET"].mean() == pytest.approx(0.1)
    pd.testing.assert_frame_equal(first, second)


def test_saved_tables_match_the_returned_ones(data_folder: Path) -> None:
    train, test = build_dataset()
    processed = data_folder / "processed"
    assert {path.stem for path in processed.glob("*.parquet")} == {*BUILDERS, "train", "test"}
    pd.testing.assert_frame_equal(pd.read_parquet(processed / "train.parquet"), train)
    pd.testing.assert_frame_equal(pd.read_parquet(processed / "test.parquet"), test)


def test_cache_is_reused_only_when_asked(data_folder: Path) -> None:
    build_table("pos_cash")
    (data_folder / "raw" / "POS_CASH_balance.csv").unlink()
    assert build_table("pos_cash", reuse_cache=True).index.tolist() == HISTORY_IDS
    with pytest.raises(FileNotFoundError):
        build_table("pos_cash")


def test_features_do_not_depend_on_the_target(data_folder: Path) -> None:
    labels = ["TARGET", "IS_HOLDOUT"]
    before, _ = build_dataset()
    write_raw(data_folder, default_ids=TRAIN_IDS[-30:])
    after, _ = build_dataset()
    assert not before["TARGET"].equals(after["TARGET"])
    pd.testing.assert_frame_equal(before.drop(columns=labels), after.drop(columns=labels))
