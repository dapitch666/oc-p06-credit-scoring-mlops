import numpy as np
import pandas as pd
import pytest

from oc_p06_credit_scoring_mlops.features import (
    APPLICATION_COLUMNS,
    BALANCE_STATUSES,
    BUREAU_BALANCE_COLUMNS,
    BUREAU_COLUMNS,
    BUREAU_REQUEST_COLUMNS,
    CREDIT_CARD_COLUMNS,
    DOCUMENT_COLUMNS,
    HOUSING_COLUMNS,
    INSTALLMENT_COLUMNS,
    POS_CASH_COLUMNS,
    PREVIOUS_COLUMNS,
    SCORE_COLUMNS,
    application_features,
    bureau_balance_features,
    bureau_features,
    credit_card_features,
    installments_features,
    pos_cash_features,
    previous_application_features,
    safe_ratio,
)

TEXT_VALUES = {
    "NAME_CONTRACT_TYPE": "Cash loans",
    "NAME_TYPE_SUITE": "Family",
    "CODE_GENDER": "F",
    "FLAG_OWN_CAR": "N",
    "FLAG_OWN_REALTY": "Y",
    "NAME_FAMILY_STATUS": "Married",
    "NAME_HOUSING_TYPE": "House / apartment",
    "NAME_EDUCATION_TYPE": "Higher education",
    "NAME_INCOME_TYPE": "Working",
    "OCCUPATION_TYPE": "Laborers",
    "ORGANIZATION_TYPE": "School",
    "WEEKDAY_APPR_PROCESS_START": "MONDAY",
    "FONDKAPREMONT_MODE": "reg oper account",
    "HOUSETYPE_MODE": "block of flats",
    "WALLSMATERIAL_MODE": "Panel",
    "EMERGENCYSTATE_MODE": "No",
}
DROPPED_COLUMNS = ("FLAG_MOBIL", "FLAG_CONT_MOBILE", "APARTMENTS_MODE", "APARTMENTS_MEDI")


@pytest.fixture
def application() -> pd.DataFrame:
    rows = 4
    data = {column: [1.0] * rows for column in (*APPLICATION_COLUMNS, *DROPPED_COLUMNS)}
    data.update({column: pd.Categorical([value] * rows) for column, value in TEXT_VALUES.items()})
    data.update({column: [0] * rows for column in DOCUMENT_COLUMNS})
    data.update(
        {
            "SK_ID_CURR": [4, 2, 3, 1],
            "TARGET": [0, 1, 0, 0],
            "AMT_CREDIT": [240_000.0] * rows,
            "AMT_ANNUITY": [12_000.0] * rows,
            "AMT_GOODS_PRICE": [200_000.0] * rows,
            "AMT_INCOME_TOTAL": [120_000.0] * rows,
            "CNT_FAM_MEMBERS": [3.0] * rows,
            "DAYS_BIRTH": [-14_610] * rows,
            "DAYS_EMPLOYED": [-1461] * rows,
        }
    )
    return pd.DataFrame(data)


def test_safe_ratio_handles_zero_missing_and_negative_values() -> None:
    numerator = pd.Series([6.0, 6.0, 0.0, np.nan, -6.0, -6.0])
    denominator = pd.Series([0.0, np.nan, 0.0, 2.0, 3.0, -3.0])
    result = safe_ratio(numerator, denominator)
    assert result.dtype == "float32"
    pd.testing.assert_series_equal(
        result, pd.Series([np.nan, np.nan, np.nan, np.nan, -2.0, 2.0], dtype="float32")
    )


def test_days_employed_code_becomes_missing_and_flagged(application: pd.DataFrame) -> None:
    application.loc[0, "DAYS_EMPLOYED"] = 365243
    result = application_features(application)
    assert np.isnan(result.loc[0, "DAYS_EMPLOYED"])
    assert np.isnan(result.loc[0, "EMPLOYED_TO_AGE"])
    assert result.loc[1, "DAYS_EMPLOYED"] == -1461
    assert result["DAYS_EMPLOYED_ANOMALY"].tolist() == [1, 0, 0, 0]


@pytest.mark.parametrize(
    ("column", "unknown"),
    [("CODE_GENDER", "XNA"), ("ORGANIZATION_TYPE", "XNA"), ("NAME_FAMILY_STATUS", "Unknown")],
)
def test_unknown_values_become_missing(
    application: pd.DataFrame, column: str, unknown: str
) -> None:
    application[column] = application[column].cat.add_categories([unknown])
    application.loc[0, column] = unknown
    result = application_features(application)
    assert len(result) == 4
    assert result[column].isna().tolist() == [True, False, False, False]
    assert unknown not in result[column].cat.categories


@pytest.mark.parametrize(
    ("flag", "columns"),
    [
        ("HOUSING_MISSING", HOUSING_COLUMNS),
        ("CREDIT_BUREAU_REQUESTS_MISSING", BUREAU_REQUEST_COLUMNS),
    ],
)
def test_family_flag_requires_all_columns_missing(
    application: pd.DataFrame, flag: str, columns: tuple[str, ...]
) -> None:
    application.loc[0, list(columns)] = np.nan
    application.loc[1, list(columns[1:])] = np.nan
    assert application_features(application)[flag].tolist() == [1, 0, 0, 0]


def test_document_count_keeps_document_3(application: pd.DataFrame) -> None:
    application.loc[1, "FLAG_DOCUMENT_3"] = 1
    application.loc[2, ["FLAG_DOCUMENT_2", "FLAG_DOCUMENT_3", "FLAG_DOCUMENT_21"]] = 1
    result = application_features(application)
    assert result["DOCUMENT_COUNT"].tolist() == [0, 1, 3, 0]
    assert result["FLAG_DOCUMENT_3"].tolist() == [0, 1, 1, 0]


def test_external_score_mean_and_count(application: pd.DataFrame) -> None:
    application[list(SCORE_COLUMNS)] = [
        [np.nan, np.nan, np.nan],
        [np.nan, 0.5, np.nan],
        [0.25, np.nan, 0.75],
        [0.25, 0.5, 0.75],
    ]
    result = application_features(application)
    assert result["EXT_SOURCE_COUNT"].tolist() == [0, 1, 2, 3]
    np.testing.assert_allclose(result["EXT_SOURCE_MEAN"], [np.nan, 0.5, 0.5, 0.5])


def test_ratios_of_a_hand_computed_client(application: pd.DataFrame) -> None:
    client = application_features(application).iloc[0]
    assert client["CREDIT_TO_INCOME"] == pytest.approx(2.0)
    assert client["ANNUITY_TO_INCOME"] == pytest.approx(0.1)
    assert client["CREDIT_TERM"] == pytest.approx(20.0)
    assert client["CREDIT_TO_GOODS"] == pytest.approx(1.2)
    assert client["EMPLOYED_TO_AGE"] == pytest.approx(0.1)
    assert client["INCOME_PER_FAMILY_MEMBER"] == pytest.approx(40_000.0)
    # 14,610 days is 40 years, and 20 monthly annuities add 20 / 12 years.
    assert client["AGE_AT_LOAN_END_YEARS"] == pytest.approx(40 + 20 / 12)


def test_zero_denominators_never_give_inf(application: pd.DataFrame) -> None:
    zeros = ["AMT_INCOME_TOTAL", "AMT_ANNUITY", "AMT_GOODS_PRICE", "CNT_FAM_MEMBERS", "DAYS_BIRTH"]
    application.loc[0, zeros] = 0
    result = application_features(application)
    assert not np.isinf(result.select_dtypes("number")).any().any()
    assert np.isnan(result.loc[0, "AGE_AT_LOAN_END_YEARS"])


def test_one_row_per_client_with_target_unchanged(application: pd.DataFrame) -> None:
    result = application_features(application)
    assert result["SK_ID_CURR"].tolist() == [4, 2, 3, 1]
    assert result["TARGET"].tolist() == [0, 1, 0, 0]


def test_works_without_target(application: pd.DataFrame) -> None:
    expected = application_features(application).drop(columns="TARGET")
    result = application_features(application.drop(columns="TARGET"))
    pd.testing.assert_frame_equal(result, expected)


def test_duplicate_client_raises(application: pd.DataFrame) -> None:
    application.loc[1, "SK_ID_CURR"] = 4
    with pytest.raises(ValueError, match="duplicate"):
        application_features(application)


def test_output_columns(application: pd.DataFrame) -> None:
    columns = application_features(application).columns
    assert len(columns) == 86
    assert columns.is_unique
    dropped = set(DROPPED_COLUMNS) | set(DOCUMENT_COLUMNS) - {"FLAG_DOCUMENT_3"}
    assert not dropped & set(columns)


def test_text_and_missing_values_are_kept_and_input_untouched(application: pd.DataFrame) -> None:
    application.loc[0, ["OCCUPATION_TYPE", "OWN_CAR_AGE"]] = np.nan
    before = application.copy()
    result = application_features(application)
    assert all(isinstance(result[column].dtype, pd.CategoricalDtype) for column in TEXT_VALUES)
    assert result.loc[0, ["OCCUPATION_TYPE", "OWN_CAR_AGE"]].isna().all()
    pd.testing.assert_frame_equal(application, before)


def make_balance(statuses: dict[int, str]) -> pd.DataFrame:
    """Build monthly rows from one status per month, the last one being month 0."""
    rows = [
        (credit, month - len(values) + 1, status)
        for credit, values in statuses.items()
        for month, status in enumerate(values)
    ]
    df = pd.DataFrame(rows, columns=list(BUREAU_BALANCE_COLUMNS))
    return df.astype({"STATUS": "category"})


def make_bureau(*credits: dict) -> pd.DataFrame:
    """Build bureau rows from defaults and the values given for each credit."""
    defaults = {column: 1.0 for column in BUREAU_COLUMNS} | {
        "SK_ID_CURR": 100,
        "CREDIT_ACTIVE": "Active",
        "CREDIT_TYPE": "Consumer credit",
        "DAYS_CREDIT": -100,
        "DAYS_CREDIT_UPDATE": -10,
    }
    rows = [defaults | {"SK_ID_BUREAU": number} | credit for number, credit in enumerate(credits)]
    return pd.DataFrame(rows).astype({"CREDIT_ACTIVE": "category", "CREDIT_TYPE": "category"})


@pytest.fixture
def no_balance() -> pd.DataFrame:
    return bureau_balance_features(make_balance({999: "0"}))


def test_balance_months_and_status_shares() -> None:
    result = bureau_balance_features(make_balance({1: "01C0", 2: "XC"}))
    assert result.index.tolist() == [1, 2]
    assert result["BUREAU_BALANCE_MONTHS"].tolist() == [4, 2]
    assert result["BUREAU_BALANCE_FIRST_MONTH"].tolist() == [-3, -1]
    assert result["BUREAU_BALANCE_LAST_MONTH"].tolist() == [0, 0]
    shares = result[[f"BUREAU_BALANCE_STATUS_{status}_SHARE" for status in BALANCE_STATUSES]]
    np.testing.assert_allclose(shares.sum(axis=1), 1)
    assert result.loc[1, "BUREAU_BALANCE_STATUS_0_SHARE"] == 0.5
    assert result.loc[1, "BUREAU_BALANCE_STATUS_5_SHARE"] == 0


def test_balance_worst_status_and_months_since_late() -> None:
    result = bureau_balance_features(make_balance({1: "31C0", 2: "XC", 3: "00", 4: "01"}))
    np.testing.assert_allclose(result["BUREAU_BALANCE_WORST_STATUS"], [3, np.nan, 0, 1])
    np.testing.assert_allclose(result["BUREAU_BALANCE_MONTHS_SINCE_LATE"], [2, np.nan, np.nan, 0])


def test_late_bureau_rows_are_dropped(no_balance: pd.DataFrame) -> None:
    bureau = make_bureau(
        {"DAYS_CREDIT_UPDATE": 0},
        {"DAYS_CREDIT_UPDATE": 5},
        {"SK_ID_CURR": 200, "DAYS_CREDIT_UPDATE": 1},
    )
    result = bureau_features(bureau, no_balance)
    assert result.index.tolist() == [100]
    assert result.loc[100, "BUREAU_CREDIT_COUNT"] == 1


def test_old_bureau_days_become_missing(no_balance: pd.DataFrame) -> None:
    columns = ["DAYS_CREDIT_ENDDATE", "DAYS_ENDDATE_FACT", "DAYS_CREDIT_UPDATE"]
    bureau = make_bureau({"CREDIT_ACTIVE": "Closed"} | dict.fromkeys(columns, -40_000))
    result = bureau_features(bureau, no_balance)
    assert result.loc[100, "BUREAU_CREDIT_COUNT"] == 1
    for name in [
        "BUREAU_DAYS_CREDIT_ENDDATE_MIN",
        "BUREAU_DAYS_CREDIT_UPDATE_MEAN",
        "BUREAU_CLOSED_DAYS_ENDDATE_FACT_MAX",
    ]:
        assert np.isnan(result.loc[100, name])


def test_negative_debts_and_limits_are_kept(no_balance: pd.DataFrame) -> None:
    bureau = make_bureau(
        {"AMT_CREDIT_SUM_DEBT": -50.0, "AMT_CREDIT_SUM_LIMIT": -20.0},
        {"AMT_CREDIT_SUM_DEBT": 10.0, "AMT_CREDIT_SUM_LIMIT": 5.0},
    )
    result = bureau_features(bureau, no_balance)
    assert result.loc[100, "BUREAU_ACTIVE_AMT_CREDIT_SUM_DEBT_SUM"] == -40
    assert result.loc[100, "BUREAU_AMT_CREDIT_SUM_LIMIT_SUM"] == -15


def test_active_and_closed_splits(no_balance: pd.DataFrame) -> None:
    bureau = make_bureau(
        {"CREDIT_ACTIVE": "Active", "AMT_CREDIT_SUM": 10.0},
        {"CREDIT_ACTIVE": "Closed", "AMT_CREDIT_SUM": 20.0},
        {"CREDIT_ACTIVE": "Sold", "AMT_CREDIT_SUM": 40.0},
        {"CREDIT_ACTIVE": "Bad debt", "AMT_CREDIT_SUM": 80.0},
    )
    client = bureau_features(bureau, no_balance).loc[100]
    assert client["BUREAU_CREDIT_COUNT"] == 4
    assert client["BUREAU_AMT_CREDIT_SUM_SUM"] == 150
    assert client["BUREAU_ACTIVE_AMT_CREDIT_SUM_SUM"] == 10
    assert client["BUREAU_CLOSED_AMT_CREDIT_SUM_SUM"] == 20
    assert client["BUREAU_STATUS_ACTIVE_SHARE"] == 0.25
    assert client["BUREAU_STATUS_SOLD_OR_BAD_DEBT_SHARE"] == 0.5


def test_fixed_columns_without_rows_in_a_category(no_balance: pd.DataFrame) -> None:
    result = bureau_features(make_bureau({"CREDIT_TYPE": "Interbank credit"}), no_balance)
    assert result.shape == (1, 113)
    assert result.loc[100, "BUREAU_TYPE_OTHER_SHARE"] == 1
    assert result.loc[100, "BUREAU_TYPE_MORTGAGE_SHARE"] == 0
    assert result.loc[100, "BUREAU_CLOSED_CREDIT_COUNT"] == 0
    assert np.isnan(result.loc[100, "BUREAU_CLOSED_AMT_CREDIT_SUM_SUM"])


def test_sum_of_only_missing_values_stays_missing(no_balance: pd.DataFrame) -> None:
    bureau = make_bureau({"AMT_ANNUITY": np.nan}, {"AMT_ANNUITY": np.nan})
    client = bureau_features(bureau, no_balance).loc[100]
    assert np.isnan(client["BUREAU_ACTIVE_AMT_ANNUITY_SUM"])
    assert client["BUREAU_ACTIVE_ANNUITY_KNOWN_SHARE"] == 0


def test_balance_features_reach_the_client() -> None:
    balance = bureau_balance_features(make_balance({0: "002", 1: "C0"}))
    bureau = make_bureau({}, {"CREDIT_ACTIVE": "Closed"}, {})
    client = bureau_features(bureau, balance).loc[100]
    assert client["BUREAU_BALANCE_MONTHS_SUM"] == 5
    assert client["BUREAU_BALANCE_WORST_STATUS_MAX"] == 2
    assert client["BUREAU_CLOSED_BALANCE_WORST_STATUS_MAX"] == 0
    assert client["BUREAU_BALANCE_STATUS_C_SHARE"] == 0.25


def test_client_keeps_oldest_latest_and_most_recent_late_month() -> None:
    balance = make_balance({0: "010", 1: "010"})
    # Credit 0 covers months -10 to -8 and credit 1 months -4 to -2.
    balance["MONTHS_BALANCE"] -= balance["SK_ID_BUREAU"].map({0: 8, 1: 2})
    client = bureau_features(make_bureau({}, {}), bureau_balance_features(balance)).loc[100]
    assert client["BUREAU_BALANCE_FIRST_MONTH_MIN"] == -10
    assert client["BUREAU_BALANCE_LAST_MONTH_MAX"] == -2
    assert client["BUREAU_BALANCE_MONTHS_SINCE_LATE_MIN"] == 3


def test_credits_without_balance_give_missing_features(no_balance: pd.DataFrame) -> None:
    client = bureau_features(make_bureau({}), no_balance).loc[100]
    assert np.isnan(client["BUREAU_BALANCE_MONTHS_SUM"])
    assert np.isnan(client["BUREAU_BALANCE_STATUS_0_SHARE"])


def test_bureau_one_row_per_client_and_inputs_untouched(no_balance: pd.DataFrame) -> None:
    bureau = make_bureau({"SK_ID_CURR": 200, "AMT_CREDIT_SUM": 0.0}, {}, {"SK_ID_CURR": 200})
    before = bureau.copy()
    result = bureau_features(bureau, no_balance)
    assert result.index.name == "SK_ID_CURR"
    assert result.index.tolist() == [100, 200]
    assert result.columns.is_unique
    assert (result["BUREAU_HAS_HISTORY"] == 1).all()
    assert not np.isinf(result.to_numpy(dtype="float64")).any()
    pd.testing.assert_frame_equal(bureau, before)


def make_previous(*applications: dict) -> pd.DataFrame:
    """Build past applications from defaults and the values given for each one."""
    defaults = {column: 1.0 for column in PREVIOUS_COLUMNS} | {
        "SK_ID_CURR": 100,
        "NAME_CONTRACT_STATUS": "Approved",
        "NAME_CONTRACT_TYPE": "Cash loans",
        "NAME_YIELD_GROUP": "middle",
        "NAME_PRODUCT_TYPE": "x-sell",
        "NAME_CLIENT_TYPE": "New",
        "CODE_REJECT_REASON": "XAP",
        "CHANNEL_TYPE": "Stone",
    }
    df = pd.DataFrame([defaults | application for application in applications])
    text = df.select_dtypes(["object", "string"]).columns
    return df.astype(dict.fromkeys(text, "category"))


def test_previous_date_code_becomes_missing_and_is_counted() -> None:
    columns = ["DAYS_LAST_DUE_1ST_VERSION", "DAYS_LAST_DUE", "DAYS_TERMINATION"]
    previous = make_previous(
        dict.fromkeys(columns, 365243),
        dict.fromkeys(columns, -30),
        dict.fromkeys(columns, np.nan),
        {"SK_ID_CURR": 200} | dict.fromkeys(columns, 365243),
    )
    result = previous_application_features(previous)
    assert result.loc[100, "PREV_APPROVED_DAYS_LAST_DUE_1ST_VERSION_MAX"] == -30
    assert result.loc[100, "PREV_APPROVED_DAYS_TERMINATION_MAX"] == -30
    # The application without a date is left out of the share.
    assert result.loc[100, "PREV_APPROVED_DAYS_LAST_DUE_CODE_SHARE"] == 0.5
    assert np.isnan(result.loc[200, "PREV_APPROVED_DAYS_TERMINATION_MAX"])
    assert result.loc[200, "PREV_APPROVED_DAYS_LAST_DUE_CODE_SHARE"] == 1


def test_negative_down_payments_become_zero() -> None:
    previous = make_previous({"AMT_DOWN_PAYMENT": -0.9, "RATE_DOWN_PAYMENT": -0.00001})
    client = previous_application_features(previous).loc[100]
    assert client["PREV_AMT_DOWN_PAYMENT_MIN"] == 0
    assert client["PREV_RATE_DOWN_PAYMENT_MIN"] == 0


def test_zero_amount_asked_becomes_missing() -> None:
    previous = make_previous(
        {"AMT_APPLICATION": 0.0, "AMT_CREDIT": 100.0},
        {"AMT_APPLICATION": 80.0, "AMT_CREDIT": 100.0},
        {"SK_ID_CURR": 200, "AMT_APPLICATION": 0.0},
    )
    result = previous_application_features(previous)
    assert result.loc[100, "PREV_AMT_APPLICATION_MIN"] == 80
    assert result.loc[100, "PREV_ASKED_TO_GRANTED_MEAN"] == pytest.approx(0.8)
    assert np.isnan(result.loc[200, "PREV_AMT_APPLICATION_MEAN"])
    assert np.isnan(result.loc[200, "PREV_ASKED_TO_GRANTED_MEAN"])


def test_zero_amount_granted_is_ignored_by_the_aggregates() -> None:
    previous = make_previous(
        {"NAME_CONTRACT_STATUS": "Canceled", "AMT_CREDIT": 0.0},
        {"AMT_CREDIT": 100.0},
    )
    client = previous_application_features(previous).loc[100]
    assert client["PREV_AMT_CREDIT_MIN"] == 100
    assert client["PREV_AMT_CREDIT_MEAN"] == 100
    assert client["PREV_APPLICATION_COUNT"] == 2


def test_asked_to_granted_is_safe_on_zero_and_missing_amounts() -> None:
    previous = make_previous(
        {"AMT_APPLICATION": 50.0, "AMT_CREDIT": 0.0},
        {"AMT_APPLICATION": 50.0, "AMT_CREDIT": np.nan},
    )
    result = previous_application_features(previous)
    assert np.isnan(result.loc[100, "PREV_ASKED_TO_GRANTED_MAX"])
    assert not np.isinf(result.to_numpy(dtype="float64")).any()


def test_approved_and_refused_splits() -> None:
    previous = make_previous(
        {"NAME_CONTRACT_STATUS": "Approved", "AMT_CREDIT": 10.0},
        {"NAME_CONTRACT_STATUS": "Approved", "AMT_CREDIT": 30.0},
        {"NAME_CONTRACT_STATUS": "Refused", "AMT_CREDIT": 80.0},
        {"NAME_CONTRACT_STATUS": "Canceled", "AMT_CREDIT": 160.0},
    )
    client = previous_application_features(previous).loc[100]
    assert client["PREV_APPLICATION_COUNT"] == 4
    assert client["PREV_APPROVED_COUNT"] == 2
    assert client["PREV_REFUSED_COUNT"] == 1
    assert client["PREV_AMT_CREDIT_MEAN"] == 70
    assert client["PREV_APPROVED_AMT_CREDIT_MEAN"] == 20
    assert client["PREV_APPROVED_AMT_CREDIT_SUM"] == 40
    assert client["PREV_REFUSED_AMT_CREDIT_MEAN"] == 80
    assert client["PREV_STATUS_APPROVED_SHARE"] == 0.5


def test_previous_columns_are_fixed_without_rows_in_a_category() -> None:
    result = previous_application_features(make_previous({"NAME_CONTRACT_STATUS": "Canceled"}))
    assert result.shape == (1, 110)
    assert result.columns.is_unique
    assert result.loc[100, "PREV_TYPE_REVOLVING_SHARE"] == 0
    assert result.loc[100, "PREV_APPROVED_COUNT"] == 0
    assert result.loc[100, "PREV_REFUSED_COUNT"] == 0
    assert np.isnan(result.loc[100, "PREV_REFUSED_AMT_CREDIT_MEAN"])
    dropped = ("RATE_INTEREST", "LAST_APPL", "GOODS_PRICE", "HOUR_APPR", "XAP")
    assert not [column for column in result if any(name in column for name in dropped)]


def test_previous_unseen_xna_and_xap_categories() -> None:
    previous = make_previous(
        {"NAME_CONTRACT_TYPE": "XNA", "NAME_YIELD_GROUP": "XNA", "CODE_REJECT_REASON": "SCOFR"},
        {"NAME_CONTRACT_TYPE": "Leasing", "CODE_REJECT_REASON": "XAP"},
    )
    client = previous_application_features(previous).loc[100]
    assert client["PREV_TYPE_OTHER_SHARE"] == 1
    assert client["PREV_YIELD_XNA_SHARE"] == 0.5
    assert client["PREV_REJECT_SCO_SHARE"] == 0.5
    assert client["PREV_REJECT_OTHER_SHARE"] == 0


def test_previous_sum_of_only_missing_values_stays_missing() -> None:
    previous = make_previous({"CNT_PAYMENT": np.nan}, {"CNT_PAYMENT": np.nan})
    client = previous_application_features(previous).loc[100]
    assert np.isnan(client["PREV_CNT_PAYMENT_SUM"])
    assert np.isnan(client["PREV_APPROVED_CNT_PAYMENT_SUM"])


def test_previous_one_row_per_client_and_input_untouched() -> None:
    previous = make_previous(
        {"SK_ID_CURR": 300, "AMT_APPLICATION": 0.0, "DAYS_LAST_DUE": 365243},
        {"AMT_DOWN_PAYMENT": -1.0},
        {"SK_ID_CURR": 300},
    )
    before = previous.copy()
    result = previous_application_features(previous)
    assert result.index.name == "SK_ID_CURR"
    # A client without a past application, such as 200, has no row.
    assert result.index.tolist() == [100, 300]
    assert (result["PREV_HAS_HISTORY"] == 1).all()
    pd.testing.assert_frame_equal(previous, before)


def make_pos(*records: dict) -> pd.DataFrame:
    """Build monthly POS rows from defaults and the values given for each one."""
    defaults = {
        "SK_ID_PREV": 1,
        "SK_ID_CURR": 100,
        "MONTHS_BALANCE": -1,
        "CNT_INSTALMENT": 12.0,
        "CNT_INSTALMENT_FUTURE": 6.0,
        "NAME_CONTRACT_STATUS": "Active",
        "SK_DPD": 0,
        "SK_DPD_DEF": 0,
    }
    df = pd.DataFrame([defaults | record for record in records], columns=list(POS_CASH_COLUMNS))
    return df.astype({"NAME_CONTRACT_STATUS": "category"})


def test_pos_keeps_large_delays_and_inconsistent_counts() -> None:
    pos = make_pos(
        {"MONTHS_BALANCE": -2, "SK_DPD": 4000},
        {"CNT_INSTALMENT": 3.0, "CNT_INSTALMENT_FUTURE": 10.0},
    )
    client = pos_cash_features(pos).loc[100]
    assert client["POS_RECORD_COUNT"] == 2
    assert client["POS_DPD_MAX"] == 4000
    assert client["POS_DPD_MEAN"] == 2000
    assert client["POS_REMAINING_INSTALMENTS"] == 10


def test_pos_status_shares_and_fixed_columns() -> None:
    statuses = ["Active", "Completed", "Demand", "Never seen"]
    pos = make_pos(*[{"NAME_CONTRACT_STATUS": status} for status in statuses])
    result = pos_cash_features(pos)
    assert result.shape == (1, 20)
    assert result.columns.is_unique
    shares = result[[column for column in result if column.startswith("POS_STATUS_")]]
    np.testing.assert_allclose(shares.sum(axis=1), 1)
    assert result.loc[100, "POS_STATUS_SIGNED_SHARE"] == 0
    assert result.loc[100, "POS_STATUS_OTHER_SHARE"] == 0.5


def test_pos_recent_and_old_lateness() -> None:
    pos = make_pos(
        {"MONTHS_BALANCE": -13, "SK_DPD": 30, "SK_DPD_DEF": 30},
        {"MONTHS_BALANCE": -12, "SK_DPD": 5},
        {"MONTHS_BALANCE": -2},
        {"MONTHS_BALANCE": -1},
        {"SK_ID_CURR": 200, "SK_ID_PREV": 2, "MONTHS_BALANCE": -20, "SK_DPD": 1},
        {"SK_ID_CURR": 300, "SK_ID_PREV": 3},
    )
    result = pos_cash_features(pos)
    assert result.loc[100, "POS_LATE_SHARE"] == 0.5
    assert result.loc[100, "POS_LATE_WITH_TOLERANCE_SHARE"] == 0.25
    assert result.loc[100, "POS_RECENT_LATE_SHARE"] == pytest.approx(1 / 3)
    assert result.loc[100, "POS_MONTHS_SINCE_LATE"] == 12
    assert result.loc[100, "POS_FIRST_MONTH"] == -13
    assert result.loc[100, "POS_LAST_MONTH"] == -1
    assert np.isnan(result.loc[200, "POS_RECENT_LATE_SHARE"])
    assert result.loc[200, "POS_MONTHS_SINCE_LATE"] == 20
    assert result.loc[300, "POS_RECENT_LATE_SHARE"] == 0
    assert np.isnan(result.loc[300, "POS_MONTHS_SINCE_LATE"])


def test_pos_loan_term_and_remaining_instalments() -> None:
    pos = make_pos(
        # Loan 1 ends at -2 and its term was shortened.
        {"SK_ID_PREV": 1, "MONTHS_BALANCE": -2, "CNT_INSTALMENT": 10.0},
        {"SK_ID_PREV": 1, "MONTHS_BALANCE": -3, "CNT_INSTALMENT": 24.0},
        {"SK_ID_PREV": 2, "CNT_INSTALMENT": 36.0, "CNT_INSTALMENT_FUTURE": 30.0},
        # Loan 3 stopped too long ago to count as open.
        {"SK_ID_PREV": 3, "MONTHS_BALANCE": -3, "CNT_INSTALMENT": 50.0},
    )
    client = pos_cash_features(pos).loc[100]
    assert client["POS_LOAN_COUNT"] == 3
    assert client["POS_LOAN_TERM_MEAN"] == 32
    assert client["POS_LOAN_TERM_MAX"] == 50
    assert client["POS_REMAINING_INSTALMENTS"] == 36


def test_pos_latest_known_term_but_last_row_for_remaining() -> None:
    missing = {"CNT_INSTALMENT": np.nan, "CNT_INSTALMENT_FUTURE": np.nan}
    pos = make_pos({"MONTHS_BALANCE": -2}, {"MONTHS_BALANCE": -1} | missing)
    client = pos_cash_features(pos).loc[100]
    assert client["POS_LOAN_TERM_MAX"] == 12
    # The sum over the only, missing, last value stays missing.
    assert np.isnan(client["POS_REMAINING_INSTALMENTS"])


def test_pos_one_row_per_client_and_input_untouched() -> None:
    pos = make_pos(
        {"SK_ID_CURR": 300, "SK_ID_PREV": 3, "MONTHS_BALANCE": -40},
        {"CNT_INSTALMENT": np.nan, "CNT_INSTALMENT_FUTURE": np.nan},
    )
    before = pos.copy()
    result = pos_cash_features(pos)
    assert result.index.name == "SK_ID_CURR"
    # A client without POS rows, such as 200, has no row.
    assert result.index.tolist() == [100, 300]
    assert (result["POS_HAS_HISTORY"] == 1).all()
    assert np.isnan(result.loc[100, "POS_LOAN_TERM_MEAN"])
    assert np.isnan(result.loc[300, "POS_REMAINING_INSTALMENTS"])
    assert not np.isinf(result.to_numpy(dtype="float64")).any()
    pd.testing.assert_frame_equal(pos, before)


def make_payments(*payments: dict) -> pd.DataFrame:
    """Build payment rows from defaults and the values given for each one."""
    defaults = {
        "SK_ID_CURR": 100,
        "SK_ID_PREV": 1,
        "NUM_INSTALMENT_VERSION": 1,
        "NUM_INSTALMENT_NUMBER": 1,
        "DAYS_INSTALMENT": -100,
        "DAYS_ENTRY_PAYMENT": -100,
        "AMT_INSTALMENT": 50.0,
        "AMT_PAYMENT": 50.0,
    }
    rows = [defaults | payment for payment in payments]
    return pd.DataFrame(rows, columns=list(INSTALLMENT_COLUMNS))


def test_partial_payments_are_added_up_before_shortfall_and_lateness() -> None:
    payments = make_payments(
        {"AMT_PAYMENT": 20.0, "DAYS_ENTRY_PAYMENT": -110},
        {"AMT_PAYMENT": 30.0, "DAYS_ENTRY_PAYMENT": -95},
    )
    client = installments_features(payments).loc[100]
    assert client["INSTAL_COUNT"] == 1
    assert client["INSTAL_SPLIT_SHARE"] == 1
    assert client["INSTAL_AMT_DUE_SUM"] == 50
    assert client["INSTAL_AMT_PAID_SUM"] == 50
    assert client["INSTAL_SHORTFALL_MAX"] == 0
    assert client["INSTAL_PAID_SHARE_MIN"] == 1
    # The last payment, 5 days after the due date, decides.
    assert client["INSTAL_DAYS_LATE_MAX"] == 5
    assert client["INSTAL_DAYS_EARLY_MAX"] == 0
    assert client["INSTAL_LATE_SHARE"] == 1


def test_installment_key_and_clipping() -> None:
    payments = make_payments(
        {"DAYS_ENTRY_PAYMENT": -110},
        {"NUM_INSTALMENT_VERSION": 2, "DAYS_ENTRY_PAYMENT": -97},
        {"NUM_INSTALMENT_NUMBER": 2},
        {"SK_ID_PREV": 2},
    )
    client = installments_features(payments).loc[100]
    assert client["INSTAL_COUNT"] == 4
    assert client["INSTAL_SPLIT_SHARE"] == 0
    assert client["INSTAL_DAYS_LATE_SUM"] == 3
    assert client["INSTAL_DAYS_EARLY_SUM"] == 10


def test_overpayment_does_not_offset_an_unpaid_amount() -> None:
    payments = make_payments(
        {"AMT_PAYMENT": 80.0},
        {"NUM_INSTALMENT_NUMBER": 2, "AMT_PAYMENT": 40.0},
    )
    client = installments_features(payments).loc[100]
    assert client["INSTAL_SHORTFALL_SUM"] == 10
    assert client["INSTAL_PAID_SHARE_MAX"] == pytest.approx(1.6)


def test_paid_share_is_safe_on_a_zero_amount_due() -> None:
    result = installments_features(make_payments({"AMT_INSTALMENT": 0.0}))
    assert np.isnan(result.loc[100, "INSTAL_PAID_SHARE_MEAN"])
    assert result.loc[100, "INSTAL_SHORTFALL_SUM"] == 0
    assert not np.isinf(result.to_numpy(dtype="float64")).any()


def test_installment_without_a_payment_stays_missing() -> None:
    missing = {"AMT_PAYMENT": np.nan, "DAYS_ENTRY_PAYMENT": np.nan}
    payments = make_payments(
        missing,
        {"SK_ID_CURR": 200} | missing,
        {"SK_ID_CURR": 200, "NUM_INSTALMENT_NUMBER": 2, "DAYS_ENTRY_PAYMENT": -90},
    )
    result = installments_features(payments)
    for column in ("AMT_PAID_SUM", "SHORTFALL_SUM", "DAYS_LATE_SUM", "LATE_SHARE"):
        assert np.isnan(result.loc[100, f"INSTAL_{column}"])
    assert result.loc[100, "INSTAL_COUNT"] == 1
    # The unpaid installment is left out of the late share.
    assert result.loc[200, "INSTAL_LATE_SHARE"] == 1
    assert result.loc[200, "INSTAL_AMT_PAID_SUM"] == 50


def test_installment_recent_lateness_boundary() -> None:
    days = [(-366, -360), (-365, -364), (-30, -30)]
    payments = make_payments(
        *[
            {"NUM_INSTALMENT_NUMBER": number, "DAYS_INSTALMENT": due, "DAYS_ENTRY_PAYMENT": paid}
            for number, (due, paid) in enumerate(days)
        ],
        {"SK_ID_CURR": 200, "DAYS_INSTALMENT": -400, "DAYS_ENTRY_PAYMENT": -400},
    )
    result = installments_features(payments)
    assert result.shape == (2, 27)
    assert result.columns.is_unique
    assert result.loc[100, "INSTAL_LATE_SHARE"] == pytest.approx(2 / 3)
    assert result.loc[100, "INSTAL_RECENT_LATE_SHARE"] == 0.5
    assert result.loc[100, "INSTAL_DAYS_SINCE_LATE"] == 365
    assert np.isnan(result.loc[200, "INSTAL_RECENT_LATE_SHARE"])
    assert np.isnan(result.loc[200, "INSTAL_DAYS_SINCE_LATE"])


def test_installments_one_row_per_client_and_input_untouched() -> None:
    payments = make_payments({"SK_ID_CURR": 300}, {}, {"SK_ID_CURR": 300})
    before = payments.copy()
    result = installments_features(payments)
    assert result.index.name == "SK_ID_CURR"
    assert result.index.tolist() == [100, 300]
    assert (result["INSTAL_HAS_HISTORY"] == 1).all()
    pd.testing.assert_frame_equal(payments, before)


def make_cards(*records: dict) -> pd.DataFrame:
    """Build monthly card rows from defaults and the values given for each one."""
    defaults = {column: 0.0 for column in CREDIT_CARD_COLUMNS} | {
        "SK_ID_PREV": 1,
        "SK_ID_CURR": 100,
        "MONTHS_BALANCE": -1,
        "NAME_CONTRACT_STATUS": "Active",
        "AMT_CREDIT_LIMIT_ACTUAL": 1000.0,
    }
    df = pd.DataFrame([defaults | record for record in records])
    return df.astype({"NAME_CONTRACT_STATUS": "category"})


def test_credit_use_is_safe_on_a_zero_limit_and_keeps_negative_balances() -> None:
    cards = make_cards(
        {"AMT_BALANCE": 500.0, "AMT_CREDIT_LIMIT_ACTUAL": 0.0},
        {"SK_ID_CURR": 200, "AMT_BALANCE": -100.0},
    )
    result = credit_card_features(cards)
    assert np.isnan(result.loc[100, "CC_CREDIT_USE_MAX"])
    assert np.isnan(result.loc[100, "CC_CREDIT_USE_RECENT"])
    assert result.loc[200, "CC_BALANCE_MEAN"] == -100
    assert result.loc[200, "CC_CREDIT_USE_MEAN"] == pytest.approx(-0.1)
    assert not np.isinf(result.to_numpy(dtype="float64")).any()


def test_recent_credit_use_and_lateness_boundaries() -> None:
    cards = make_cards(
        {"MONTHS_BALANCE": -13, "AMT_BALANCE": 900.0, "SK_DPD": 30},
        {"MONTHS_BALANCE": -12, "SK_DPD": 5, "SK_DPD_DEF": 5},
        {"MONTHS_BALANCE": -4, "AMT_BALANCE": 700.0},
        {"MONTHS_BALANCE": -3, "AMT_BALANCE": 200.0},
        {"MONTHS_BALANCE": -1, "AMT_BALANCE": 400.0},
        {"SK_ID_CURR": 200, "MONTHS_BALANCE": -20},
    )
    result = credit_card_features(cards)
    assert result.loc[100, "CC_CREDIT_USE_RECENT"] == pytest.approx(0.3)
    assert result.loc[100, "CC_CREDIT_USE_MAX"] == pytest.approx(0.9)
    assert result.loc[100, "CC_LATE_SHARE"] == pytest.approx(0.4)
    assert result.loc[100, "CC_LATE_WITH_TOLERANCE_SHARE"] == pytest.approx(0.2)
    assert result.loc[100, "CC_RECENT_LATE_SHARE"] == 0.25
    assert result.loc[100, "CC_MONTHS_SINCE_LATE"] == 12
    assert np.isnan(result.loc[200, "CC_CREDIT_USE_RECENT"])
    assert np.isnan(result.loc[200, "CC_RECENT_LATE_SHARE"])


def test_card_status_shares_and_fixed_columns() -> None:
    statuses = ["Active", "Completed", "Demand", "Never seen"]
    result = credit_card_features(
        make_cards(*[{"NAME_CONTRACT_STATUS": status} for status in statuses])
    )
    assert result.shape == (1, 38)
    assert result.columns.is_unique
    shares = result[[column for column in result if column.startswith("CC_STATUS_")]]
    np.testing.assert_allclose(shares.sum(axis=1), 1)
    assert result.loc[100, "CC_STATUS_SIGNED_SHARE"] == 0
    assert result.loc[100, "CC_STATUS_OTHER_SHARE"] == 0.5


def test_card_sum_of_only_missing_values_stays_missing() -> None:
    cards = make_cards(*[{"AMT_DRAWINGS_ATM_CURRENT": np.nan}] * 2)
    client = credit_card_features(cards).loc[100]
    assert np.isnan(client["CC_CASH_DRAWINGS_SUM"])
    assert client["CC_DRAWINGS_SUM"] == 0


def test_cards_one_row_per_client_and_input_untouched() -> None:
    cards = make_cards({"SK_ID_CURR": 300, "SK_ID_PREV": 3}, {}, {"SK_ID_PREV": 2})
    before = cards.copy()
    result = credit_card_features(cards)
    assert result.index.name == "SK_ID_CURR"
    assert result.index.tolist() == [100, 300]
    assert result.loc[100, "CC_CARD_COUNT"] == 2
    assert (result["CC_HAS_HISTORY"] == 1).all()
    pd.testing.assert_frame_equal(cards, before)
