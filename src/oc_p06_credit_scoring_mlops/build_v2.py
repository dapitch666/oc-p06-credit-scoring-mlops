"""Build the version 2 feature tables on top of the cached version 1 tables."""

import pandas as pd

from oc_p06_credit_scoring_mlops.build import join_features
from oc_p06_credit_scoring_mlops.config import processed_dir
from oc_p06_credit_scoring_mlops.data import read_table
from oc_p06_credit_scoring_mlops.features import (
    BUREAU_BALANCE_COLUMNS,
    BUREAU_COLUMNS,
    INSTALLMENT_COLUMNS,
    bureau_balance_features,
)
from oc_p06_credit_scoring_mlops.features_v2 import (
    PREVIOUS_V2_COLUMNS,
    bureau_window_features,
    cross_features,
    installments_v2_features,
    previous_v2_features,
)

TABLES = ("installments", "loans", "previous_application", "bureau")


def v2_dir():
    """Return the folder of the version 2 client tables."""
    return processed_dir() / "v2"


def _path(name: str):
    return v2_dir() / f"{name}.parquet"


def _save(name: str, table: pd.DataFrame) -> pd.DataFrame:
    v2_dir().mkdir(parents=True, exist_ok=True)
    table.to_parquet(_path(name))
    return table


def build_tables(reuse_cache: bool = False) -> list[pd.DataFrame]:
    """Aggregate the three raw tables per client, or read their cached Parquet files."""
    if reuse_cache and all(_path(name).exists() for name in TABLES):
        return [pd.read_parquet(_path(name)) for name in TABLES if name != "loans"]
    # Each raw table is read, aggregated and freed before the next one.
    installments, loans = installments_v2_features(
        read_table("installments_payments", INSTALLMENT_COLUMNS)
    )
    _save("installments", installments)
    _save("loans", loans)
    previous = _save(
        "previous_application",
        previous_v2_features(read_table("previous_application", PREVIOUS_V2_COLUMNS), loans),
    )
    balance = bureau_balance_features(read_table("bureau_balance", BUREAU_BALANCE_COLUMNS))
    bureau = _save("bureau", bureau_window_features(read_table("bureau", BUREAU_COLUMNS), balance))
    return [installments, previous, bureau]


def add_v2_features(table: pd.DataFrame, client_tables: list[pd.DataFrame]) -> pd.DataFrame:
    """Join the client tables to a version 1 table, then add the cross features."""
    joined = join_features(table, client_tables)
    # A client absent from a table has no record there, as in version 1: the counts are zero.
    counts = [name for t in client_tables for name in t.columns if name.endswith("COUNT")]
    joined[counts] = joined[counts].fillna(0).astype("int16")
    return pd.concat([joined, cross_features(joined)], axis=1)


def build_v2(reuse_cache: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build, save and return the version 2 train and test tables from the version 1 files."""
    sources = [processed_dir() / f"{name}.parquet" for name in ("train", "test")]
    missing = [path.name for path in sources if not path.exists()]
    if missing:
        raise FileNotFoundError(f"build the version 1 tables first, missing: {missing}")
    client_tables = build_tables(reuse_cache)
    train, test = (add_v2_features(pd.read_parquet(path), client_tables) for path in sources)
    train.to_parquet(processed_dir() / "train_v2.parquet", index=False)
    test.to_parquet(processed_dir() / "test_v2.parquet", index=False)
    return train, test
