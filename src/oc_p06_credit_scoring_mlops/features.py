"""Feature engineering of the Home Credit tables."""

import pandas as pd

# Placeholder found in some day columns.
DAYS_CODE = 365243
UNKNOWN_VALUES = {
    "CODE_GENDER": "XNA",
    "ORGANIZATION_TYPE": "XNA",
    "NAME_FAMILY_STATUS": "Unknown",
}

KEY_COLUMNS = ("SK_ID_CURR", "TARGET")
LOAN_COLUMNS = (
    "NAME_CONTRACT_TYPE",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
    "NAME_TYPE_SUITE",
)
CLIENT_COLUMNS = (
    "CODE_GENDER",
    "FLAG_OWN_CAR",
    "FLAG_OWN_REALTY",
    "OWN_CAR_AGE",
    "CNT_CHILDREN",
    "CNT_FAM_MEMBERS",
    "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE",
    "NAME_EDUCATION_TYPE",
    "DAYS_BIRTH",
    "AMT_INCOME_TOTAL",
)
JOB_COLUMNS = ("NAME_INCOME_TYPE", "OCCUPATION_TYPE", "ORGANIZATION_TYPE", "DAYS_EMPLOYED")
CONTACT_COLUMNS = (
    "DAYS_REGISTRATION",
    "DAYS_ID_PUBLISH",
    "DAYS_LAST_PHONE_CHANGE",
    "FLAG_EMP_PHONE",
    "FLAG_WORK_PHONE",
    "FLAG_PHONE",
    "FLAG_EMAIL",
)
REGION_COLUMNS = (
    "REGION_POPULATION_RELATIVE",
    "REGION_RATING_CLIENT",
    "REGION_RATING_CLIENT_W_CITY",
    "REG_REGION_NOT_LIVE_REGION",
    "REG_REGION_NOT_WORK_REGION",
    "LIVE_REGION_NOT_WORK_REGION",
    "REG_CITY_NOT_LIVE_CITY",
    "REG_CITY_NOT_WORK_CITY",
    "LIVE_CITY_NOT_WORK_CITY",
    "WEEKDAY_APPR_PROCESS_START",
    "HOUR_APPR_PROCESS_START",
)
SCORE_COLUMNS = ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3")
HOUSING_COLUMNS = (
    "APARTMENTS_AVG",
    "BASEMENTAREA_AVG",
    "YEARS_BEGINEXPLUATATION_AVG",
    "YEARS_BUILD_AVG",
    "COMMONAREA_AVG",
    "ELEVATORS_AVG",
    "ENTRANCES_AVG",
    "FLOORSMAX_AVG",
    "FLOORSMIN_AVG",
    "LANDAREA_AVG",
    "LIVINGAPARTMENTS_AVG",
    "LIVINGAREA_AVG",
    "NONLIVINGAPARTMENTS_AVG",
    "NONLIVINGAREA_AVG",
    "TOTALAREA_MODE",
    "FONDKAPREMONT_MODE",
    "HOUSETYPE_MODE",
    "WALLSMATERIAL_MODE",
    "EMERGENCYSTATE_MODE",
)
SOCIAL_CIRCLE_COLUMNS = (
    "OBS_30_CNT_SOCIAL_CIRCLE",
    "DEF_30_CNT_SOCIAL_CIRCLE",
    "OBS_60_CNT_SOCIAL_CIRCLE",
    "DEF_60_CNT_SOCIAL_CIRCLE",
)
BUREAU_REQUEST_COLUMNS = tuple(
    f"AMT_REQ_CREDIT_BUREAU_{period}" for period in ("HOUR", "DAY", "WEEK", "MON", "QRT", "YEAR")
)
DOCUMENT_COLUMNS = tuple(f"FLAG_DOCUMENT_{number}" for number in range(2, 22))

KEPT_COLUMNS = (
    *KEY_COLUMNS,
    *LOAN_COLUMNS,
    *CLIENT_COLUMNS,
    *JOB_COLUMNS,
    *CONTACT_COLUMNS,
    *REGION_COLUMNS,
    *SCORE_COLUMNS,
    *HOUSING_COLUMNS,
    *SOCIAL_CIRCLE_COLUMNS,
    "FLAG_DOCUMENT_3",
    *BUREAU_REQUEST_COLUMNS,
)
APPLICATION_COLUMNS = (
    *KEPT_COLUMNS,
    *(column for column in DOCUMENT_COLUMNS if column != "FLAG_DOCUMENT_3"),
)


BUREAU_BALANCE_COLUMNS = ("SK_ID_BUREAU", "MONTHS_BALANCE", "STATUS")
BUREAU_COLUMNS = (
    "SK_ID_CURR",
    "SK_ID_BUREAU",
    "CREDIT_ACTIVE",
    "CREDIT_TYPE",
    "DAYS_CREDIT",
    "DAYS_CREDIT_ENDDATE",
    "DAYS_ENDDATE_FACT",
    "DAYS_CREDIT_UPDATE",
    "CREDIT_DAY_OVERDUE",
    "AMT_CREDIT_MAX_OVERDUE",
    "AMT_CREDIT_SUM",
    "AMT_CREDIT_SUM_DEBT",
    "AMT_CREDIT_SUM_OVERDUE",
    "AMT_CREDIT_SUM_LIMIT",
    "AMT_ANNUITY",
    "CNT_CREDIT_PROLONG",
)
# No credit of a current client can be more than 100 years old.
OLDEST_BUREAU_DAY = -36500
CLEANED_BUREAU_DAYS = ("DAYS_CREDIT_ENDDATE", "DAYS_ENDDATE_FACT", "DAYS_CREDIT_UPDATE")
# Apart from C closed and X unknown, 0 to 5 are increasing days-past-due levels.
BALANCE_STATUSES = ("0", "1", "2", "3", "4", "5", "C", "X")
DPD_STATUSES = ("0", "1", "2", "3", "4", "5")
LATE_STATUSES = ("1", "2", "3", "4", "5")
CREDIT_TYPE_GROUPS = {
    "Consumer credit": "CONSUMER",
    "Credit card": "CREDIT_CARD",
    "Car loan": "CAR",
    "Mortgage": "MORTGAGE",
    "Microloan": "MICROLOAN",
}
BUREAU_AGGREGATIONS = {
    "DAYS_CREDIT": ("min", "max", "mean"),
    "DAYS_CREDIT_ENDDATE": ("min", "max", "mean"),
    "DAYS_CREDIT_UPDATE": ("mean",),
    "CREDIT_DAY_OVERDUE": ("max", "mean"),
    "AMT_CREDIT_MAX_OVERDUE": ("mean",),
    "AMT_CREDIT_SUM": ("max", "mean", "sum"),
    "AMT_CREDIT_SUM_DEBT": ("max", "mean", "sum"),
    "AMT_CREDIT_SUM_OVERDUE": ("mean", "sum"),
    "AMT_CREDIT_SUM_LIMIT": ("mean", "sum"),
    "AMT_ANNUITY": ("max", "mean", "sum"),
    "CNT_CREDIT_PROLONG": ("sum",),
    "BUREAU_BALANCE_MONTHS": ("mean", "sum"),
    "BUREAU_BALANCE_FIRST_MONTH": ("min",),
    "BUREAU_BALANCE_LAST_MONTH": ("max",),
    "BUREAU_BALANCE_WORST_STATUS": ("max",),
    "BUREAU_BALANCE_MONTHS_SINCE_LATE": ("min",),
}


PREVIOUS_CODED_DAYS = ("DAYS_LAST_DUE_1ST_VERSION", "DAYS_LAST_DUE", "DAYS_TERMINATION")
PREVIOUS_DOWN_PAYMENT_COLUMNS = ("AMT_DOWN_PAYMENT", "RATE_DOWN_PAYMENT")
# Output label, then the group of each value. Values not listed go to OTHER.
PREVIOUS_CATEGORIES = {
    "NAME_CONTRACT_STATUS": (
        "STATUS",
        {
            "Approved": "APPROVED",
            "Canceled": "CANCELED",
            "Refused": "REFUSED",
            "Unused offer": "UNUSED_OFFER",
        },
    ),
    "NAME_CONTRACT_TYPE": (
        "TYPE",
        {"Cash loans": "CASH", "Consumer loans": "CONSUMER", "Revolving loans": "REVOLVING"},
    ),
    "NAME_YIELD_GROUP": (
        "YIELD",
        {
            "low_action": "LOW_ACTION",
            "low_normal": "LOW_NORMAL",
            "middle": "MIDDLE",
            "high": "HIGH",
            "XNA": "XNA",
        },
    ),
    "NAME_PRODUCT_TYPE": ("PRODUCT", {"x-sell": "X_SELL", "walk-in": "WALK_IN", "XNA": "XNA"}),
    "NAME_CLIENT_TYPE": (
        "CLIENT",
        {"New": "NEW", "Repeater": "REPEATER", "Refreshed": "REFRESHED"},
    ),
    # XAP means the application was not refused, so it gets no share column.
    "CODE_REJECT_REASON": (
        "REJECT",
        {
            "HC": "HC",
            "LIMIT": "LIMIT",
            "SCO": "SCO",
            "SCOFR": "SCO",
            "CLIENT": "CLIENT",
            "XAP": None,
        },
    ),
    "CHANNEL_TYPE": (
        "CHANNEL",
        {
            "Credit and cash offices": "CREDIT_AND_CASH_OFFICES",
            "Country-wide": "COUNTRY_WIDE",
            "Stone": "STONE",
            "Regional / Local": "REGIONAL_LOCAL",
        },
    ),
}
PREVIOUS_COLUMNS = (
    "SK_ID_CURR",
    "AMT_ANNUITY",
    "AMT_APPLICATION",
    "AMT_CREDIT",
    *PREVIOUS_DOWN_PAYMENT_COLUMNS,
    "DAYS_DECISION",
    "CNT_PAYMENT",
    *PREVIOUS_CODED_DAYS,
    *PREVIOUS_CATEGORIES,
)
PREVIOUS_AGGREGATIONS = {
    **{
        column: ("min", "max", "mean")
        for column in (
            "AMT_ANNUITY",
            "AMT_APPLICATION",
            "AMT_CREDIT",
            *PREVIOUS_DOWN_PAYMENT_COLUMNS,
            "DAYS_DECISION",
            "ASKED_TO_GRANTED",
        )
    },
    "CNT_PAYMENT": ("mean", "sum"),
}


POS_CASH_COLUMNS = (
    "SK_ID_PREV",
    "SK_ID_CURR",
    "MONTHS_BALANCE",
    "CNT_INSTALMENT",
    "CNT_INSTALMENT_FUTURE",
    "NAME_CONTRACT_STATUS",
    "SK_DPD",
    "SK_DPD_DEF",
)
DPD_AGGREGATIONS = {"DPD": ("max", "mean"), "DPD_WITH_TOLERANCE": ("max", "mean")}
# In both monthly tables, the other statuses each cover less than 0.1% of rows.
MONTHLY_STATUSES = {"Active": "ACTIVE", "Completed": "COMPLETED", "Signed": "SIGNED"}
RECENT_MONTHS = 12
RECENT_DAYS = 365
RECENT_USE_MONTHS = 3
# Many running loans were last reported two months before the application, few earlier.
OPEN_LOAN_FIRST_MONTH = -2


INSTALLMENT_KEY = (
    "SK_ID_CURR",
    "SK_ID_PREV",
    "NUM_INSTALMENT_VERSION",
    "NUM_INSTALMENT_NUMBER",
)
INSTALLMENT_COLUMNS = (
    *INSTALLMENT_KEY,
    "DAYS_INSTALMENT",
    "DAYS_ENTRY_PAYMENT",
    "AMT_INSTALMENT",
    "AMT_PAYMENT",
)
INSTALLMENT_AGGREGATIONS = {
    "DAYS_LATE": ("max", "mean", "sum"),
    "DAYS_EARLY": ("max", "mean", "sum"),
    "PAID_SHARE": ("min", "max", "mean"),
    "SHORTFALL": ("max", "mean", "sum"),
    "AMT_DUE": ("max", "mean", "sum"),
    "AMT_PAID": ("min", "max", "mean", "sum"),
    "PAYMENT_DAY": ("max", "mean"),
}
CREDIT_CARD_NAMES = {
    "AMT_BALANCE": "BALANCE",
    "AMT_CREDIT_LIMIT_ACTUAL": "CREDIT_LIMIT",
    "AMT_INST_MIN_REGULARITY": "MIN_INSTALMENT",
    "AMT_DRAWINGS_CURRENT": "DRAWINGS",
    "AMT_DRAWINGS_ATM_CURRENT": "CASH_DRAWINGS",
    "CNT_DRAWINGS_CURRENT": "DRAWING_COUNT",
    "AMT_PAYMENT_TOTAL_CURRENT": "PAYMENT",
    "SK_DPD": "DPD",
    "SK_DPD_DEF": "DPD_WITH_TOLERANCE",
}
CREDIT_CARD_COLUMNS = (
    "SK_ID_PREV",
    "SK_ID_CURR",
    "MONTHS_BALANCE",
    "NAME_CONTRACT_STATUS",
    *CREDIT_CARD_NAMES,
)
CREDIT_CARD_AGGREGATIONS = {
    **{column: ("mean", "max") for column in ("BALANCE", "CREDIT_LIMIT", "MIN_INSTALMENT")},
    **{
        column: ("mean", "max", "sum")
        for column in ("DRAWINGS", "CASH_DRAWINGS", "DRAWING_COUNT", "PAYMENT")
    },
    "CREDIT_USE": ("mean", "max"),
    **DPD_AGGREGATIONS,
}


def safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Divide two series, giving a missing value for a zero or missing denominator."""
    return (numerator / denominator.where(denominator != 0)).astype("float32")


def application_features(application: pd.DataFrame) -> pd.DataFrame:
    """Clean and enrich applications; AGE_AT_LOAN_END_YEARS assumes monthly annuities."""
    if application["SK_ID_CURR"].duplicated().any():
        raise ValueError("application holds duplicate SK_ID_CURR")
    # Applications to score, such as the test file, have no TARGET.
    kept = [column for column in KEPT_COLUMNS if column != "TARGET" or column in application]
    df = application[kept].copy()

    for column, unknown in UNKNOWN_VALUES.items():
        values = df[column].astype("category")
        if unknown in values.cat.categories:
            values = values.cat.remove_categories([unknown])
        df[column] = values

    anomaly = df["DAYS_EMPLOYED"] == DAYS_CODE
    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].astype("float32").mask(anomaly)

    credit_term = safe_ratio(df["AMT_CREDIT"], df["AMT_ANNUITY"])
    age_years = -df["DAYS_BIRTH"] / 365.25
    new_columns = {
        "DAYS_EMPLOYED_ANOMALY": anomaly.astype("int8"),
        "HOUSING_MISSING": df[list(HOUSING_COLUMNS)].isna().all(axis=1).astype("int8"),
        "CREDIT_BUREAU_REQUESTS_MISSING": (
            df[list(BUREAU_REQUEST_COLUMNS)].isna().all(axis=1).astype("int8")
        ),
        "DOCUMENT_COUNT": application[list(DOCUMENT_COLUMNS)].sum(axis=1).astype("int8"),
        "EXT_SOURCE_MEAN": df[list(SCORE_COLUMNS)].mean(axis=1).astype("float32"),
        "EXT_SOURCE_COUNT": df[list(SCORE_COLUMNS)].notna().sum(axis=1).astype("int8"),
        "CREDIT_TO_INCOME": safe_ratio(df["AMT_CREDIT"], df["AMT_INCOME_TOTAL"]),
        "ANNUITY_TO_INCOME": safe_ratio(df["AMT_ANNUITY"], df["AMT_INCOME_TOTAL"]),
        "CREDIT_TERM": credit_term,
        "CREDIT_TO_GOODS": safe_ratio(df["AMT_CREDIT"], df["AMT_GOODS_PRICE"]),
        "EMPLOYED_TO_AGE": safe_ratio(df["DAYS_EMPLOYED"], df["DAYS_BIRTH"]),
        "INCOME_PER_FAMILY_MEMBER": safe_ratio(df["AMT_INCOME_TOTAL"], df["CNT_FAM_MEMBERS"]),
        "AGE_AT_LOAN_END_YEARS": (age_years + credit_term / 12).astype("float32"),
    }
    return df.assign(**new_columns)


def bureau_balance_features(balance: pd.DataFrame) -> pd.DataFrame:
    """Aggregate the monthly statuses of each bureau credit."""
    months = balance.groupby("SK_ID_BUREAU")["MONTHS_BALANCE"].agg(["size", "min", "max"])
    counts = balance.groupby(["SK_ID_BUREAU", "STATUS"], observed=True).size().unstack(fill_value=0)
    counts.columns = counts.columns.astype(str)
    counts = counts.reindex(index=months.index, columns=list(BALANCE_STATUSES), fill_value=0)

    reached = counts[list(DPD_STATUSES)] > 0
    levels = reached * [int(status) for status in DPD_STATUSES]
    late = balance["STATUS"].isin(LATE_STATUSES)
    last_late = balance[late].groupby("SK_ID_BUREAU")["MONTHS_BALANCE"].max()

    features = {
        "MONTHS": months["size"],
        "FIRST_MONTH": months["min"],
        "LAST_MONTH": months["max"],
        **{
            f"STATUS_{status}_SHARE": safe_ratio(counts[status], months["size"])
            for status in BALANCE_STATUSES
        },
        "WORST_STATUS": levels.max(axis=1).where(reached.any(axis=1)),
        # MONTHS_BALANCE counts back from the application, so 0 is the latest month.
        "MONTHS_SINCE_LATE": -last_late.astype("float32").reindex(months.index),
    }
    return (
        pd.DataFrame(features, index=months.index).astype("float32").add_prefix("BUREAU_BALANCE_")
    )


def _aggregate_rows(
    rows: pd.DataFrame,
    prefix: str,
    count_name: str,
    aggregations: dict[str, tuple[str, ...]],
    clients: pd.Index,
) -> pd.DataFrame:
    grouped = rows.groupby("SK_ID_CURR")
    features = {count_name: grouped.size()}
    for column, statistics in aggregations.items():
        for statistic in statistics:
            # A sum over only missing values must stay missing, not become 0.
            values = (
                grouped[column].sum(min_count=1)
                if statistic == "sum"
                else grouped[column].agg(statistic)
            )
            name = f"{prefix}{column.removeprefix('BUREAU_')}_{statistic.upper()}"
            features[name] = values.astype("float32")
    result = pd.DataFrame(features, index=clients)
    result[count_name] = result[count_name].fillna(0).astype("int16")
    return result


def clean_credits(bureau: pd.DataFrame, balance: pd.DataFrame) -> pd.DataFrame:
    """Drop credits updated after the application, clean the day columns and add the balance."""
    # Rows updated after the application hold information that was not available then.
    credits = bureau[~(bureau["DAYS_CREDIT_UPDATE"] > 0)].copy()
    for column in CLEANED_BUREAU_DAYS:
        credits[column] = (
            credits[column].astype("float32").mask(credits[column] < OLDEST_BUREAU_DAY)
        )
    return credits.join(balance, on="SK_ID_BUREAU")


def bureau_features(bureau: pd.DataFrame, balance: pd.DataFrame) -> pd.DataFrame:
    """Aggregate bureau credits per client; debt totals are net of credit card credit balances."""
    credits = clean_credits(bureau, balance)
    clients = pd.Index(credits["SK_ID_CURR"].unique(), name="SK_ID_CURR").sort_values()
    active = credits[credits["CREDIT_ACTIVE"] == "Active"]
    closed = credits[credits["CREDIT_ACTIVE"] == "Closed"]
    splits = [
        _aggregate_rows(subset, prefix, f"{prefix}CREDIT_COUNT", BUREAU_AGGREGATIONS, clients)
        for subset, prefix in [
            (credits, "BUREAU_"),
            (active, "BUREAU_ACTIVE_"),
            (closed, "BUREAU_CLOSED_"),
        ]
    ]

    kind = credits["CREDIT_TYPE"].astype(object).map(CREDIT_TYPE_GROUPS).fillna("OTHER")
    flags = {
        "STATUS_ACTIVE_SHARE": credits["CREDIT_ACTIVE"] == "Active",
        "STATUS_CLOSED_SHARE": credits["CREDIT_ACTIVE"] == "Closed",
        "STATUS_SOLD_OR_BAD_DEBT_SHARE": credits["CREDIT_ACTIVE"].isin(["Sold", "Bad debt"]),
        **{
            f"TYPE_{group}_SHARE": kind == group
            for group in (*CREDIT_TYPE_GROUPS.values(), "OTHER")
        },
    }
    shares = pd.DataFrame(flags).groupby(credits["SK_ID_CURR"]).mean()
    balance_shares = [f"BUREAU_BALANCE_STATUS_{status}_SHARE" for status in BALANCE_STATUSES]
    others = {
        "BUREAU_HAS_HISTORY": pd.Series(1, index=clients, dtype="int8"),
        **{f"BUREAU_{name}": shares[name].astype("float32") for name in shares},
        **credits.groupby("SK_ID_CURR")[balance_shares].mean().astype("float32"),
        "BUREAU_CLOSED_DAYS_ENDDATE_FACT_MAX": closed.groupby("SK_ID_CURR")[
            "DAYS_ENDDATE_FACT"
        ].max(),
        "BUREAU_ACTIVE_ANNUITY_KNOWN_SHARE": (
            active["AMT_ANNUITY"].notna().groupby(active["SK_ID_CURR"]).mean().astype("float32")
        ),
    }
    return pd.concat([pd.DataFrame(others, index=clients), *splits], axis=1)


def previous_application_features(previous: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per client; a zero amount means none asked or granted, mostly canceled/refused."""
    rows = previous[list(PREVIOUS_COLUMNS)].copy()
    for column in PREVIOUS_CODED_DAYS:
        rows[column] = rows[column].astype("float32")
    last_due_code = (rows["DAYS_LAST_DUE"] == DAYS_CODE).where(rows["DAYS_LAST_DUE"].notna())
    for column in PREVIOUS_CODED_DAYS:
        rows[column] = rows[column].mask(rows[column] == DAYS_CODE)
    for column in PREVIOUS_DOWN_PAYMENT_COLUMNS:
        rows[column] = rows[column].clip(lower=0)
    # Most zeros are canceled or refused cash loans, and would pull the minimum and mean down.
    for column in ("AMT_APPLICATION", "AMT_CREDIT"):
        rows[column] = rows[column].where(rows[column] != 0)
    rows["ASKED_TO_GRANTED"] = safe_ratio(rows["AMT_APPLICATION"], rows["AMT_CREDIT"])

    clients = pd.Index(rows["SK_ID_CURR"].unique(), name="SK_ID_CURR").sort_values()
    approved = rows[rows["NAME_CONTRACT_STATUS"] == "Approved"]
    refused = rows[rows["NAME_CONTRACT_STATUS"] == "Refused"]
    splits = [
        _aggregate_rows(subset, prefix, count_name, PREVIOUS_AGGREGATIONS, clients)
        for subset, prefix, count_name in [
            (rows, "PREV_", "PREV_APPLICATION_COUNT"),
            (approved, "PREV_APPROVED_", "PREV_APPROVED_COUNT"),
            (refused, "PREV_REFUSED_", "PREV_REFUSED_COUNT"),
        ]
    ]

    flags = {}
    for column, (label, groups) in PREVIOUS_CATEGORIES.items():
        values = rows[column].astype(object)
        kind = values.map(groups).where(values.isin(groups), "OTHER")
        for group in dict.fromkeys([*groups.values(), "OTHER"]):
            if group is not None:
                flags[f"PREV_{label}_{group}_SHARE"] = kind == group
    shares = pd.DataFrame(flags).groupby(rows["SK_ID_CURR"]).mean().astype("float32")

    by_client = approved.groupby("SK_ID_CURR")
    others = {
        "PREV_HAS_HISTORY": pd.Series(1, index=clients, dtype="int8"),
        "PREV_APPROVED_AMT_CREDIT_SUM": by_client["AMT_CREDIT"].sum(min_count=1),
        "PREV_APPROVED_DAYS_LAST_DUE_1ST_VERSION_MAX": by_client["DAYS_LAST_DUE_1ST_VERSION"].max(),
        "PREV_APPROVED_DAYS_TERMINATION_MAX": by_client["DAYS_TERMINATION"].max(),
        "PREV_APPROVED_DAYS_LAST_DUE_CODE_SHARE": (
            last_due_code.loc[approved.index]
            .astype("float32")
            .groupby(approved["SK_ID_CURR"])
            .mean()
        ),
    }
    return pd.concat([pd.DataFrame(others, index=clients), shares, *splits], axis=1)


def _status_shares(status: pd.Series, prefix: str) -> dict[str, pd.Series]:
    flags = {
        f"{prefix}STATUS_{label}_SHARE": status == value
        for value, label in MONTHLY_STATUSES.items()
    }
    return flags | {f"{prefix}STATUS_OTHER_SHARE": ~status.isin(MONTHLY_STATUSES)}


def _monthly_lateness(rows: pd.DataFrame, prefix: str) -> dict[str, pd.Series]:
    client = rows["SK_ID_CURR"]
    month = rows["MONTHS_BALANCE"]
    late = rows["DPD"] > 0
    recent = month >= -RECENT_MONTHS
    flags = {
        f"{prefix}LATE_SHARE": late,
        f"{prefix}LATE_WITH_TOLERANCE_SHARE": rows["DPD_WITH_TOLERANCE"] > 0,
    }
    shares = pd.DataFrame(flags).groupby(client).mean().astype("float32")
    return {
        **{name: shares[name] for name in shares},
        f"{prefix}RECENT_LATE_SHARE": (
            late[recent].groupby(client[recent]).mean().astype("float32")
        ),
        # MONTHS_BALANCE counts back from the application, so -1 is the latest month.
        f"{prefix}MONTHS_SINCE_LATE": -month[late].groupby(client[late]).max().astype("float32"),
    }


def pos_cash_features(pos: pd.DataFrame) -> pd.DataFrame:
    """Aggregate monthly POS and cash loan rows per client, keeping every row."""
    rows = pos[list(POS_CASH_COLUMNS)].rename(
        columns={"SK_DPD": "DPD", "SK_DPD_DEF": "DPD_WITH_TOLERANCE"}
    )
    clients = pd.Index(rows["SK_ID_CURR"].unique(), name="SK_ID_CURR").sort_values()
    delays = _aggregate_rows(rows, "POS_", "POS_RECORD_COUNT", DPD_AGGREGATIONS, clients)

    client = rows["SK_ID_CURR"]
    month = rows["MONTHS_BALANCE"]
    lateness = _monthly_lateness(rows, "POS_")
    flags = {
        "POS_LATE_SHARE": lateness.pop("POS_LATE_SHARE"),
        "POS_LATE_WITH_TOLERANCE_SHARE": lateness.pop("POS_LATE_WITH_TOLERANCE_SHARE"),
    }
    statuses = pd.DataFrame(_status_shares(rows["NAME_CONTRACT_STATUS"], "POS_"))
    shares = pd.DataFrame(flags).join(statuses.groupby(client).mean().astype("float32"))

    ordered = rows[["SK_ID_CURR", "SK_ID_PREV", "MONTHS_BALANCE", "CNT_INSTALMENT"]].sort_values(
        "MONTHS_BALANCE"
    )
    # groupby last() skips missing values, so it gives the latest known term of each loan.
    terms = (
        ordered.groupby(["SK_ID_CURR", "SK_ID_PREV"])["CNT_INSTALMENT"].last().groupby("SK_ID_CURR")
    )
    last_rows = rows.sort_values("MONTHS_BALANCE").drop_duplicates("SK_ID_PREV", keep="last")
    open_loans = last_rows[last_rows["MONTHS_BALANCE"] >= OPEN_LOAN_FIRST_MONTH]

    by_client = month.groupby(client)
    others = {
        "POS_HAS_HISTORY": pd.Series(1, index=clients, dtype="int8"),
        "POS_LOAN_COUNT": rows.groupby("SK_ID_CURR")["SK_ID_PREV"].nunique().astype("int16"),
        "POS_FIRST_MONTH": by_client.min(),
        "POS_LAST_MONTH": by_client.max(),
        **lateness,
        "POS_LOAN_TERM_MEAN": terms.mean().astype("float32"),
        "POS_LOAN_TERM_MAX": terms.max().astype("float32"),
        "POS_REMAINING_INSTALMENTS": (
            open_loans.groupby("SK_ID_CURR")["CNT_INSTALMENT_FUTURE"]
            .sum(min_count=1)
            .astype("float32")
        ),
    }
    return pd.concat([pd.DataFrame(others, index=clients), shares, delays], axis=1)


def collapse_installments(payments: pd.DataFrame) -> pd.DataFrame:
    """Return one row per installment, with its payments added up and its lateness."""
    grouped = payments.groupby(list(INSTALLMENT_KEY), sort=False)
    rows = pd.DataFrame(
        {
            "DUE_DAY": grouped["DAYS_INSTALMENT"].first(),
            "AMT_DUE": grouped["AMT_INSTALMENT"].first(),
            "AMT_PAID": grouped["AMT_PAYMENT"].sum(min_count=1),
            "PAYMENT_DAY": grouped["DAYS_ENTRY_PAYMENT"].max(),
            "PAYMENT_COUNT": grouped["AMT_PAYMENT"].count(),
        }
    ).reset_index()
    delay = rows["PAYMENT_DAY"] - rows["DUE_DAY"]
    rows["DAYS_LATE"] = delay.clip(lower=0)
    rows["DAYS_EARLY"] = (-delay).clip(lower=0)
    rows["PAID_SHARE"] = safe_ratio(rows["AMT_PAID"], rows["AMT_DUE"])
    # An overpayment must not offset what is unpaid on another installment.
    rows["SHORTFALL"] = (rows["AMT_DUE"] - rows["AMT_PAID"]).clip(lower=0)
    return rows


def installments_features(payments: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per client, after adding up the payments of each installment."""
    rows = collapse_installments(payments)
    clients = pd.Index(rows["SK_ID_CURR"].unique(), name="SK_ID_CURR").sort_values()
    aggregates = _aggregate_rows(rows, "INSTAL_", "INSTAL_COUNT", INSTALLMENT_AGGREGATIONS, clients)

    client = rows["SK_ID_CURR"]
    # Without a recorded payment, lateness is unknown rather than false.
    late = (rows["DAYS_LATE"] > 0).where(rows["DAYS_LATE"].notna()).astype("float32")
    recent = rows["DUE_DAY"] >= -RECENT_DAYS
    was_late = late == 1
    split = rows["PAYMENT_COUNT"] > 1
    others = {
        "INSTAL_HAS_HISTORY": pd.Series(1, index=clients, dtype="int8"),
        "INSTAL_SPLIT_SHARE": split.groupby(client).mean().astype("float32"),
        "INSTAL_LATE_SHARE": late.groupby(client).mean(),
        "INSTAL_RECENT_LATE_SHARE": late[recent].groupby(client[recent]).mean(),
        "INSTAL_DAYS_SINCE_LATE": (
            -rows.loc[was_late, "DUE_DAY"].groupby(client[was_late]).max().astype("float32")
        ),
    }
    return pd.concat([pd.DataFrame(others, index=clients), aggregates], axis=1)


def credit_card_features(cards: pd.DataFrame) -> pd.DataFrame:
    """Aggregate monthly credit card rows per client, keeping every row."""
    rows = cards[list(CREDIT_CARD_COLUMNS)].rename(columns=CREDIT_CARD_NAMES)
    rows["CREDIT_USE"] = safe_ratio(rows["BALANCE"], rows["CREDIT_LIMIT"])
    clients = pd.Index(rows["SK_ID_CURR"].unique(), name="SK_ID_CURR").sort_values()
    aggregates = _aggregate_rows(rows, "CC_", "CC_RECORD_COUNT", CREDIT_CARD_AGGREGATIONS, clients)

    client = rows["SK_ID_CURR"]
    month = rows["MONTHS_BALANCE"]
    statuses = pd.DataFrame(_status_shares(rows["NAME_CONTRACT_STATUS"], "CC_"))
    recent = month >= -RECENT_USE_MONTHS
    by_client = month.groupby(client)
    others = {
        "CC_HAS_HISTORY": pd.Series(1, index=clients, dtype="int8"),
        "CC_CARD_COUNT": rows.groupby("SK_ID_CURR")["SK_ID_PREV"].nunique().astype("int16"),
        "CC_FIRST_MONTH": by_client.min(),
        "CC_LAST_MONTH": by_client.max(),
        "CC_CREDIT_USE_RECENT": rows.loc[recent, "CREDIT_USE"].groupby(client[recent]).mean(),
        **_monthly_lateness(rows, "CC_"),
    }
    shares = statuses.groupby(client).mean().astype("float32")
    return pd.concat([pd.DataFrame(others, index=clients), shares, aggregates], axis=1)
