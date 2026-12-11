"""Feature engineering of the Home Credit tables."""

import pandas as pd

DAYS_EMPLOYED_CODE = 365243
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

    anomaly = df["DAYS_EMPLOYED"] == DAYS_EMPLOYED_CODE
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
