from pathlib import Path

import pandas as pd
import pytest
from test_build import TRAIN_IDS, raw_frame, write_raw

from oc_p06_credit_scoring_mlops import config
from oc_p06_credit_scoring_mlops.build import build_dataset
from oc_p06_credit_scoring_mlops.build_v2 import TABLES, build_tables, build_v2, v2_dir
from oc_p06_credit_scoring_mlops.config import processed_dir
from oc_p06_credit_scoring_mlops.features_v2 import PREVIOUS_V2_COLUMNS


@pytest.fixture
def v1_folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setenv(config.DATA_DIR_ENV, str(tmp_path))
    write_raw(tmp_path, default_ids=TRAIN_IDS[:10])
    build_dataset()
    previous = raw_frame(
        PREVIOUS_V2_COLUMNS,
        [1000, 2000],
        SK_ID_PREV=[1, 2],
        NAME_CONTRACT_STATUS="Approved",
        NAME_CONTRACT_TYPE="Cash loans",
        DAYS_DECISION=-30,
    )
    previous.to_csv(tmp_path / "raw" / "previous_application.csv", index=False)
    return tmp_path


def test_v2_adds_columns_and_keeps_rows_holdout_and_version_1(v1_folder: Path) -> None:
    v1_train = pd.read_parquet(processed_dir() / "train.parquet")
    v1_test = pd.read_parquet(processed_dir() / "test.parquet")
    train, test = build_v2()
    assert len(train.columns) > len(v1_train.columns)
    assert list(train.columns[: len(v1_train.columns)]) == list(v1_train.columns)
    pd.testing.assert_frame_equal(train[v1_train.columns], v1_train)
    pd.testing.assert_frame_equal(test[v1_test.columns], v1_test)
    assert train.columns.is_unique
    features = train.drop(columns=["TARGET", "IS_HOLDOUT"])
    assert list(features.columns) == list(test.columns)
    pd.testing.assert_series_equal(features.dtypes, test.dtypes)
    assert train["SK_ID_CURR"].tolist() == TRAIN_IDS


def test_v2_files_are_separate_from_version_1(v1_folder: Path) -> None:
    before = (processed_dir() / "train.parquet").read_bytes()
    build_v2()
    assert (processed_dir() / "train_v2.parquet").exists()
    assert (processed_dir() / "test_v2.parquet").exists()
    assert all((v2_dir() / f"{name}.parquet").exists() for name in TABLES)
    assert (processed_dir() / "train.parquet").read_bytes() == before


def test_absent_clients_have_zero_counts_and_missing_amounts(v1_folder: Path) -> None:
    train, _ = build_v2()
    absent = train[train["SK_ID_CURR"] != 1000]
    assert (absent["PREV_LAST36M_COUNT"] == 0).all()
    assert (absent["BUREAU_LAST36M_COUNT"] == 0).all()
    assert (absent["INSTAL_LAST_LOAN_INSTALMENT_COUNT"] == 0).all()
    assert absent["PREV_LAST36M_AMT_CREDIT_SUM"].isna().all()


def test_features_do_not_depend_on_the_target(v1_folder: Path) -> None:
    first, _ = build_v2()
    train = pd.read_parquet(processed_dir() / "train.parquet")
    train["TARGET"] = 1 - train["TARGET"]
    train.to_parquet(processed_dir() / "train.parquet", index=False)
    second, _ = build_v2()
    columns = [name for name in first.columns if name not in ("TARGET", "IS_HOLDOUT")]
    pd.testing.assert_frame_equal(first[columns], second[columns])


def test_cache_is_reused_only_when_asked(v1_folder: Path) -> None:
    build_tables()
    marker = pd.read_parquet(v2_dir() / "bureau.parquet").assign(MARKER=1)
    marker.to_parquet(v2_dir() / "bureau.parquet")
    assert "MARKER" in build_tables(reuse_cache=True)[-1]
    assert "MARKER" not in build_tables()[-1]


def test_version_1_tables_are_required(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(config.DATA_DIR_ENV, str(tmp_path))
    with pytest.raises(FileNotFoundError, match="version 1"):
        build_v2()
