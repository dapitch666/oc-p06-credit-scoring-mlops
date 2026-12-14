"""Build the train and test feature tables from the raw files and cache them as Parquet."""

from collections.abc import Callable, Sequence

import pandas as pd

from oc_p06_credit_scoring_mlops.config import processed_dir
from oc_p06_credit_scoring_mlops.data import downcast, read_table
from oc_p06_credit_scoring_mlops.features import (
    APPLICATION_COLUMNS,
    BUREAU_BALANCE_COLUMNS,
    BUREAU_COLUMNS,
    CREDIT_CARD_COLUMNS,
    INSTALLMENT_COLUMNS,
    POS_CASH_COLUMNS,
    PREVIOUS_COLUMNS,
    application_features,
    bureau_balance_features,
    bureau_features,
    credit_card_features,
    installments_features,
    pos_cash_features,
    previous_application_features,
)
from oc_p06_credit_scoring_mlops.split import assign_holdout

HISTORY_FLAGS = (
    "BUREAU_HAS_HISTORY",
    "PREV_HAS_HISTORY",
    "POS_HAS_HISTORY",
    "INSTAL_HAS_HISTORY",
    "CC_HAS_HISTORY",
)
RECORD_COUNTS = (
    "BUREAU_CREDIT_COUNT",
    "BUREAU_ACTIVE_CREDIT_COUNT",
    "BUREAU_CLOSED_CREDIT_COUNT",
    "PREV_APPLICATION_COUNT",
    "PREV_APPROVED_COUNT",
    "PREV_REFUSED_COUNT",
    "POS_RECORD_COUNT",
    "POS_LOAN_COUNT",
    "INSTAL_COUNT",
    "CC_RECORD_COUNT",
    "CC_CARD_COUNT",
)


def _bureau() -> pd.DataFrame:
    balance = bureau_balance_features(read_table("bureau_balance", BUREAU_BALANCE_COLUMNS))
    return bureau_features(read_table("bureau", BUREAU_COLUMNS), balance)


# Each raw table is read inside its builder, so it is freed once aggregated.
BUILDERS: dict[str, Callable[[], pd.DataFrame]] = {
    "bureau": _bureau,
    "previous_application": lambda: previous_application_features(
        read_table("previous_application", PREVIOUS_COLUMNS)
    ),
    "pos_cash": lambda: pos_cash_features(read_table("POS_CASH_balance", POS_CASH_COLUMNS)),
    "installments": lambda: installments_features(
        read_table("installments_payments", INSTALLMENT_COLUMNS)
    ),
    "credit_card": lambda: credit_card_features(
        read_table("credit_card_balance", CREDIT_CARD_COLUMNS)
    ),
}


def build_table(name: str, reuse_cache: bool = False) -> pd.DataFrame:
    """Aggregate one source per client, or read its cached Parquet file when asked."""
    path = processed_dir() / f"{name}.parquet"
    if reuse_cache and path.exists():
        return pd.read_parquet(path)
    features = BUILDERS[name]()
    path.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(path)
    return features


def join_features(applications: pd.DataFrame, tables: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Left-join client tables to applications and record absent history as zero."""
    if applications["SK_ID_CURR"].duplicated().any():
        raise ValueError("applications hold duplicate SK_ID_CURR")
    joined = applications
    for table in tables:
        if table.index.duplicated().any():
            raise ValueError("a feature table holds duplicate SK_ID_CURR")
        repeated = joined.columns.intersection(table.columns)
        if len(repeated):
            raise ValueError(f"columns present on both sides of the join: {list(repeated)}")
        joined = joined.join(table, on="SK_ID_CURR", how="left")

    # A client absent from a table has no history and no record there: both are observed zeros.
    zeros = {
        **{column: "int8" for column in HISTORY_FLAGS},
        **{column: "int16" for column in RECORD_COUNTS},
    }
    zeros = {column: dtype for column, dtype in zeros.items() if column in joined}
    joined = joined.fillna(dict.fromkeys(zeros, 0)).astype(zeros)
    wide = joined.select_dtypes("float64").columns
    return joined.astype(dict.fromkeys(wide, "float32"))


def build_dataset(reuse_cache: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build, save and return the train table, with IS_HOLDOUT, and the test table."""
    tables = [build_table(name, reuse_cache) for name in BUILDERS]

    train_raw = read_table("application_train", APPLICATION_COLUMNS)
    test_raw = read_table(
        "application_test", [column for column in APPLICATION_COLUMNS if column != "TARGET"]
    )
    # Stacking gives both files the same types and categories. Nothing is fitted on the rows.
    applications = downcast(pd.concat([train_raw, test_raw], ignore_index=True))
    joined = join_features(application_features(applications), tables)

    train = joined.iloc[: len(train_raw)].copy()
    train["TARGET"] = train["TARGET"].astype("int8")
    train["IS_HOLDOUT"] = assign_holdout(train["SK_ID_CURR"], train["TARGET"])
    test = joined.iloc[len(train_raw) :].drop(columns="TARGET").reset_index(drop=True)

    processed_dir().mkdir(parents=True, exist_ok=True)
    train.to_parquet(processed_dir() / "train.parquet", index=False)
    test.to_parquet(processed_dir() / "test.parquet", index=False)
    return train, test
