"""Version 2 features (rates, debts, windows, trends) adapted from https://www.kaggle.com/code/jsaguiar/lightgbm-7th-place-solution/script."""

import numpy as np
import pandas as pd

from oc_p06_credit_scoring_mlops.features import (
    DAYS_CODE,
    SCORE_COLUMNS,
    _aggregate_rows,
    clean_credits,
    collapse_installments,
    safe_ratio,
)

# The solution counts a month as 30 days.
DAYS_PER_MONTH = 30
WINDOW_MONTHS = (6, 12, 24, 36)
TREND_PERIODS = (12, 24, 60, 120)

PREVIOUS_V2_COLUMNS = (
    "SK_ID_PREV",
    "SK_ID_CURR",
    "NAME_CONTRACT_STATUS",
    "NAME_CONTRACT_TYPE",
    "AMT_ANNUITY",
    "AMT_APPLICATION",
    "AMT_CREDIT",
    "DAYS_DECISION",
    "CNT_PAYMENT",
    "DAYS_LAST_DUE_1ST_VERSION",
    "DAYS_LAST_DUE",
)
CONTRACT_TYPES = {
    "CASH": "Cash loans",
    "CONSUMER": "Consumer loans",
    "REVOLVING": "Revolving loans",
}
APPROVED_AGGREGATIONS = {
    "INTEREST_RATE": ("min", "max", "mean"),
    "CREDIT_TERM": ("max", "mean"),
}
CONTRACT_TYPE_AGGREGATIONS = {"INTEREST_RATE": ("min", "mean", "max", "var")}
ACTIVE_AGGREGATIONS = {
    "INTEREST_RATE": ("mean",),
    "AMT_ANNUITY": ("max", "sum"),
    "AMT_APPLICATION": ("max", "mean"),
    "AMT_CREDIT": ("sum",),
    "DAYS_DECISION": ("min", "mean"),
    "CNT_PAYMENT": ("mean", "sum"),
    "DAYS_LAST_DUE_1ST_VERSION": ("min", "max", "mean"),
    "AMT_PAID": ("sum",),
    "INSTALMENT_PAYMENT_DIFF": ("mean", "max"),
    "REMAINING_DEBT": ("max", "mean", "sum"),
    "REPAYMENT_RATIO": ("mean",),
}
PREVIOUS_WINDOW_AGGREGATIONS = {
    "AMT_CREDIT": ("sum",),
    "AMT_ANNUITY": ("mean", "max"),
    "INTEREST_RATE": ("mean", "max"),
    "DAYS_DECISION": ("min", "mean"),
    "DAYS_LAST_DUE_1ST_VERSION": ("min", "max", "mean"),
    "APPLICATION_CREDIT_DIFF": ("min",),
    "APPLICATION_CREDIT_RATIO": ("min", "max", "mean"),
    **{f"TYPE_{label}": ("mean",) for label in CONTRACT_TYPES},
}
BUREAU_WINDOW_AGGREGATIONS = {
    "AMT_CREDIT_MAX_OVERDUE": ("max", "mean"),
    "AMT_CREDIT_SUM_OVERDUE": ("mean",),
    "AMT_CREDIT_SUM": ("max", "sum"),
    "AMT_CREDIT_SUM_DEBT": ("mean", "sum"),
    "CREDIT_TO_DEBT": ("mean",),
    "DEBT_CREDIT_DIFF": ("mean",),
    "STATUS_ZERO_SHARE": ("mean",),
    "STATUS_LATE_SHARE": ("mean",),
}
CROSS_COLUMNS = (
    *SCORE_COLUMNS,
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_INCOME_TOTAL",
    "DAYS_BIRTH",
    "DAYS_EMPLOYED",
    "CREDIT_TERM",
    "BUREAU_AMT_CREDIT_SUM_MEAN",
    "BUREAU_ACTIVE_AMT_CREDIT_SUM_SUM",
    "BUREAU_DAYS_CREDIT_MEAN",
    "PREV_APPROVED_DAYS_DECISION_MEAN",
    *(f"PREV_APPROVED_AMT_CREDIT_{statistic}" for statistic in ("MIN", "MAX", "MEAN")),
    *(f"INSTAL_AMT_PAID_{statistic}" for statistic in ("MIN", "MAX", "MEAN")),
    *(f"PREV_APPROVED_AMT_ANNUITY_{statistic}" for statistic in ("MAX", "MEAN")),
    *(f"PREV_APPROVED_CREDIT_TERM_{statistic}" for statistic in ("MAX", "MEAN")),
)
LATE_BALANCE_SHARES = tuple(f"BUREAU_BALANCE_STATUS_{status}_SHARE" for status in "12345")


def _aggregate(
    rows: pd.DataFrame,
    prefix: str,
    aggregations: dict[str, tuple[str, ...]],
    clients: pd.Index,
) -> pd.DataFrame:
    """Aggregate rows per client without a row count."""
    counted = _aggregate_rows(rows, prefix, "COUNT", aggregations, clients)
    return counted.drop(columns="COUNT")


def _windows(
    rows: pd.DataFrame,
    day_column: str,
    prefix: str,
    aggregations: dict[str, tuple[str, ...]],
    clients: pd.Index,
) -> list[pd.DataFrame]:
    """Aggregate the rows of the last 6, 12, 24 and 36 months, with a row count each."""
    results = []
    for months in WINDOW_MONTHS:
        recent = rows[rows[day_column] >= -DAYS_PER_MONTH * months]
        name = f"{prefix}LAST{months}M_"
        results.append(_aggregate_rows(recent, name, f"{name}COUNT", aggregations, clients))
    return results


def bureau_window_features(bureau: pd.DataFrame, balance: pd.DataFrame) -> pd.DataFrame:
    """Aggregate the bureau credits opened in the last 6, 12, 24 and 36 months."""
    credits = clean_credits(bureau, balance)
    credit, debt = credits["AMT_CREDIT_SUM"], credits["AMT_CREDIT_SUM_DEBT"]
    credits["CREDIT_TO_DEBT"] = safe_ratio(credit, debt)
    credits["DEBT_CREDIT_DIFF"] = (credit - debt).astype("float32")
    credits["STATUS_ZERO_SHARE"] = credits["BUREAU_BALANCE_STATUS_0_SHARE"]
    credits["STATUS_LATE_SHARE"] = credits[list(LATE_BALANCE_SHARES)].sum(axis=1, min_count=1)
    clients = pd.Index(credits["SK_ID_CURR"].unique(), name="SK_ID_CURR").sort_values()
    windows = _windows(credits, "DAYS_CREDIT", "BUREAU_", BUREAU_WINDOW_AGGREGATIONS, clients)
    return pd.concat(windows, axis=1)


def _slopes(
    client: pd.Series, rank: pd.Series, values: pd.Series, periods: int, name: str
) -> pd.Series:
    """Least-squares slope of the known values over the last installments, newest first."""
    keep = (rank < periods) & values.notna()
    x = rank[keep].to_numpy("float64")
    y = values[keep].to_numpy("float64")
    sums = (
        pd.DataFrame({"n": 1.0, "x": x, "y": y, "xy": x * y, "xx": x * x})
        .groupby(client[keep].to_numpy())
        .sum()
    )
    slope = (sums["n"] * sums["xy"] - sums["x"] * sums["y"]) / (
        sums["n"] * sums["xx"] - sums["x"] ** 2
    )
    # One point has no slope.
    return slope.where(sums["n"] >= 2).rename(name).astype("float32")


def _last_loan_features(rows: pd.DataFrame) -> pd.DataFrame:
    """Describe the loan holding the latest installment of each client."""
    last_loan = rows.drop_duplicates("SK_ID_CURR").set_index("SK_ID_CURR")["SK_ID_PREV"]
    is_last = rows["SK_ID_PREV"].to_numpy() == rows["SK_ID_CURR"].map(last_loan).to_numpy()
    last = rows[is_last]
    late = (last["DAYS_LATE"] > 0).where(last["DAYS_LATE"].notna())
    over = (last["OVERPAYMENT"] > 0).where(last["OVERPAYMENT"].notna())
    grouped = last.groupby("SK_ID_CURR")
    features = {"INSTALMENT_COUNT": grouped.size().astype("int16")}
    for statistic in ("sum", "mean", "max", "std"):
        features[f"DAYS_LATE_{statistic.upper()}"] = grouped["DAYS_LATE"].agg(statistic)
    features["LATE_SHARE"] = late.groupby(last["SK_ID_CURR"]).mean()
    for statistic in ("sum", "mean", "max", "min", "std"):
        features[f"OVERPAYMENT_{statistic.upper()}"] = grouped["OVERPAYMENT"].agg(statistic)
    features["OVERPAID_SHARE"] = over.groupby(last["SK_ID_CURR"]).mean()
    result = pd.DataFrame(features)
    floats = result.columns.drop("INSTALMENT_COUNT")
    return result.astype(dict.fromkeys(floats, "float32")).add_prefix("INSTAL_LAST_LOAN_")


def installments_v2_features(payments: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the trend and last loan features per client and the amounts due and paid per loan."""
    rows = collapse_installments(payments)[
        ["SK_ID_CURR", "SK_ID_PREV", "NUM_INSTALMENT_NUMBER", "DUE_DAY", "DAYS_LATE"]
        + ["AMT_DUE", "AMT_PAID"]
    ]
    # Positive when the client paid more than the amount due, negative when less.
    rows["OVERPAYMENT"] = (rows["AMT_PAID"] - rows["AMT_DUE"]).astype("float32")

    amounts = rows[["AMT_DUE", "AMT_PAID"]].astype("float64")
    by_loan = amounts.groupby(rows["SK_ID_PREV"])
    loans = pd.DataFrame(
        {
            "LOAN_AMT_DUE": by_loan["AMT_DUE"].sum(),
            "LOAN_AMT_PAID": by_loan["AMT_PAID"].sum(min_count=1),
        }
    )
    del amounts

    # The latest installment first, so that rank 0 is the most recent one of the client.
    rows = rows.sort_values(
        ["SK_ID_CURR", "DUE_DAY", "SK_ID_PREV", "NUM_INSTALMENT_NUMBER"],
        ascending=[True, False, False, False],
        kind="stable",
    ).reset_index(drop=True)
    client = rows["SK_ID_CURR"]
    rank = rows.groupby("SK_ID_CURR").cumcount()
    trends = []
    for periods in TREND_PERIODS:
        for column in ("DAYS_LATE", "OVERPAYMENT"):
            name = f"INSTAL_TREND_{column}_{periods}"
            trends.append(_slopes(client, rank, rows[column], periods, name))
    clients = pd.concat([*trends, _last_loan_features(rows)], axis=1)
    clients.index.name = "SK_ID_CURR"
    return clients.sort_index(), loans


def previous_v2_features(previous: pd.DataFrame, loans: pd.DataFrame) -> pd.DataFrame:
    """Aggregate rates, active loan debts and recent windows of the past applications."""
    rows = previous[list(PREVIOUS_V2_COLUMNS)].copy()
    active_code = rows["DAYS_LAST_DUE"] == DAYS_CODE
    rows["DAYS_LAST_DUE_1ST_VERSION"] = (
        rows["DAYS_LAST_DUE_1ST_VERSION"]
        .astype("float32")
        .mask(rows["DAYS_LAST_DUE_1ST_VERSION"] == DAYS_CODE)
    )
    for column in ("AMT_APPLICATION", "AMT_CREDIT"):
        rows[column] = rows[column].where(rows[column] != 0)
    annuity = rows["AMT_ANNUITY"].astype("float64")
    term = rows["CNT_PAYMENT"].astype("float64")
    term = term.where(term > 0)
    # A flat monthly rate: what is paid in total over the credit, per month of the term.
    paid_in_total = annuity.where(annuity > 0) * term
    rows["INTEREST_RATE"] = ((paid_in_total / rows["AMT_CREDIT"] - 1) / term).astype("float32")
    rows["CREDIT_TERM"] = safe_ratio(rows["AMT_CREDIT"], rows["AMT_ANNUITY"])
    rows["APPLICATION_CREDIT_DIFF"] = (rows["AMT_APPLICATION"] - rows["AMT_CREDIT"]).astype(
        "float32"
    )
    rows["APPLICATION_CREDIT_RATIO"] = safe_ratio(rows["AMT_APPLICATION"], rows["AMT_CREDIT"])
    for label, value in CONTRACT_TYPES.items():
        rows[f"TYPE_{label}"] = (rows["NAME_CONTRACT_TYPE"] == value).astype("float32")
    rows = rows.join(loans, on="SK_ID_PREV")

    clients = pd.Index(rows["SK_ID_CURR"].unique(), name="SK_ID_CURR").sort_values()
    approved = rows[rows["NAME_CONTRACT_STATUS"] == "Approved"]
    parts = [_aggregate(approved, "PREV_APPROVED_", APPROVED_AGGREGATIONS, clients)]
    for label, value in CONTRACT_TYPES.items():
        if label != "REVOLVING":
            kind = rows[rows["NAME_CONTRACT_TYPE"] == value]
            prefix = f"PREV_{label}_"
            parts.append(_aggregate(kind, prefix, CONTRACT_TYPE_AGGREGATIONS, clients))

    # An approved loan whose last due date carries the code is still running.
    active = approved[active_code.loc[approved.index]].copy()
    active["AMT_PAID"] = active["LOAN_AMT_PAID"]
    active["REMAINING_DEBT"] = (active["AMT_CREDIT"] - active["AMT_PAID"]).astype("float32")
    active["REPAYMENT_RATIO"] = safe_ratio(active["AMT_PAID"], active["AMT_CREDIT"])
    active["INSTALMENT_PAYMENT_DIFF"] = (active["LOAN_AMT_DUE"] - active["AMT_PAID"]).astype(
        "float32"
    )
    parts.append(
        _aggregate_rows(active, "PREV_ACTIVE_", "PREV_ACTIVE_COUNT", ACTIVE_AGGREGATIONS, clients)
    )
    # Only loans with a known payment history count, so that a missing one does not lower the ratio.
    known = active[active["AMT_PAID"].notna()]
    by_client = known.groupby("SK_ID_CURR")
    ratio = safe_ratio(by_client["AMT_PAID"].sum(), by_client["AMT_CREDIT"].sum())
    parts.append(
        ratio.reindex(clients)
        .astype("float32")
        .rename("PREV_ACTIVE_TOTAL_REPAYMENT_RATIO")
        .to_frame()
    )
    parts.extend(_windows(rows, "DAYS_DECISION", "PREV_", PREVIOUS_WINDOW_AGGREGATIONS, clients))
    return pd.concat(parts, axis=1)


def cross_features(table: pd.DataFrame) -> pd.DataFrame:
    """Return ratios between tables and combinations of the external scores, row by row."""
    missing = [column for column in CROSS_COLUMNS if column not in table]
    if missing:
        raise ValueError(f"the table lacks the columns {missing}")
    scores = table[list(SCORE_COLUMNS)].astype("float64")
    credit, annuity = table["AMT_CREDIT"], table["AMT_ANNUITY"]
    features: dict[str, pd.Series] = {
        # The product of the scores is missing as soon as one score is.
        "EXT_SOURCE_PRODUCT": scores.prod(axis=1, skipna=False),
        "EXT_SOURCE_MIN": scores.min(axis=1),
        "EXT_SOURCE_MAX": scores.max(axis=1),
        "EXT_SOURCE_STD": scores.std(axis=1),
        "EXT_SOURCE_SPREAD": scores.max(axis=1) - scores.min(axis=1),
        "BUREAU_CREDIT_MEAN_TO_INCOME": safe_ratio(
            table["BUREAU_AMT_CREDIT_SUM_MEAN"], table["AMT_INCOME_TOTAL"]
        ),
        "BUREAU_ACTIVE_CREDIT_SUM_TO_INCOME": safe_ratio(
            table["BUREAU_ACTIVE_AMT_CREDIT_SUM_SUM"], table["AMT_INCOME_TOTAL"]
        ),
    }
    for statistic in ("MIN", "MAX", "MEAN"):
        features[f"PREV_APPROVED_CREDIT_{statistic}_TO_CURRENT"] = safe_ratio(
            table[f"PREV_APPROVED_AMT_CREDIT_{statistic}"], credit
        )
        features[f"INSTAL_PAID_{statistic}_TO_ANNUITY"] = safe_ratio(
            table[f"INSTAL_AMT_PAID_{statistic}"], annuity
        )
    for statistic in ("MAX", "MEAN"):
        features[f"PREV_APPROVED_ANNUITY_{statistic}_TO_CURRENT"] = safe_ratio(
            table[f"PREV_APPROVED_AMT_ANNUITY_{statistic}"], annuity
        )
        features[f"PREV_APPROVED_TERM_{statistic}_TO_CURRENT"] = safe_ratio(
            table[f"PREV_APPROVED_CREDIT_TERM_{statistic}"], table["CREDIT_TERM"]
        )
    for days, label in (
        ("PREV_APPROVED_DAYS_DECISION_MEAN", "PREV_DECISION"),
        ("BUREAU_DAYS_CREDIT_MEAN", "BUREAU_CREDIT"),
    ):
        features[f"{label}_DAYS_TO_BIRTH"] = safe_ratio(table[days], table["DAYS_BIRTH"])
        features[f"{label}_DAYS_TO_EMPLOYED"] = safe_ratio(table[days], table["DAYS_EMPLOYED"])
    result = pd.DataFrame(features, index=table.index).astype("float32")
    return result.replace([np.inf, -np.inf], np.nan)
