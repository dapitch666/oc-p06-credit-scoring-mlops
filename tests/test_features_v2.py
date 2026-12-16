import numpy as np
import pandas as pd
import pytest
from test_features import make_balance, make_bureau, make_payments

from oc_p06_credit_scoring_mlops.features import bureau_balance_features
from oc_p06_credit_scoring_mlops.features_v2 import (
    CROSS_COLUMNS,
    PREVIOUS_V2_COLUMNS,
    TREND_PERIODS,
    bureau_window_features,
    cross_features,
    installments_v2_features,
    previous_v2_features,
)


def make_previous(*applications: dict) -> pd.DataFrame:
    """Build past applications from defaults and the values given for each one."""
    defaults = {
        "SK_ID_CURR": 100,
        "NAME_CONTRACT_STATUS": "Approved",
        "NAME_CONTRACT_TYPE": "Cash loans",
        "AMT_ANNUITY": 100.0,
        "AMT_APPLICATION": 1000.0,
        "AMT_CREDIT": 1000.0,
        "DAYS_DECISION": -10,
        "CNT_PAYMENT": 12.0,
        "DAYS_LAST_DUE_1ST_VERSION": -5.0,
        "DAYS_LAST_DUE": -5.0,
    }
    rows = [defaults | {"SK_ID_PREV": number} | item for number, item in enumerate(applications)]
    df = pd.DataFrame(rows, columns=list(PREVIOUS_V2_COLUMNS))
    return df.astype({"NAME_CONTRACT_STATUS": "category", "NAME_CONTRACT_TYPE": "category"})


def make_loans(**loans: tuple[float, float]) -> pd.DataFrame:
    """Build the amounts due and paid per loan, keyed by loan number."""
    frame = pd.DataFrame(
        {int(name.removeprefix("loan")): amounts for name, amounts in loans.items()},
        index=["LOAN_AMT_DUE", "LOAN_AMT_PAID"],
    ).T
    frame.index.name = "SK_ID_PREV"
    return frame


NO_LOANS = make_loans()


def test_interest_rate_is_a_flat_monthly_rate() -> None:
    previous = make_previous(
        {"AMT_ANNUITY": 100.0, "CNT_PAYMENT": 12.0, "AMT_CREDIT": 1000.0},
        {"AMT_ANNUITY": 50.0, "CNT_PAYMENT": 10.0, "AMT_CREDIT": 400.0},
    )
    client = previous_v2_features(previous, NO_LOANS).loc[100]
    assert client["PREV_APPROVED_INTEREST_RATE_MIN"] == pytest.approx(0.2 / 12)
    assert client["PREV_APPROVED_INTEREST_RATE_MAX"] == pytest.approx(0.025)
    assert client["PREV_APPROVED_INTEREST_RATE_MEAN"] == pytest.approx((0.2 / 12 + 0.025) / 2)
    assert client["PREV_CASH_INTEREST_RATE_MAX"] == pytest.approx(0.025)


@pytest.mark.parametrize(
    "values",
    [
        {"CNT_PAYMENT": 0.0},
        {"CNT_PAYMENT": np.nan},
        {"AMT_ANNUITY": 0.0},
        {"AMT_ANNUITY": np.nan},
        {"AMT_CREDIT": 0.0},
    ],
)
def test_interest_rate_is_missing_when_it_cannot_be_computed(values: dict) -> None:
    result = previous_v2_features(make_previous(values), NO_LOANS)
    assert np.isnan(result.loc[100, "PREV_APPROVED_INTEREST_RATE_MEAN"])
    assert not np.isinf(result.to_numpy(dtype="float64")).any()


def test_remaining_debt_counts_only_approved_loans_with_the_date_code() -> None:
    running = {"DAYS_LAST_DUE": 365243}
    previous = make_previous(
        running | {"AMT_CREDIT": 1000.0},
        running | {"AMT_CREDIT": 500.0},
        {"AMT_CREDIT": 700.0},
        running | {"NAME_CONTRACT_STATUS": "Refused", "AMT_CREDIT": 900.0},
        running | {"SK_ID_CURR": 200},
    )
    # The second running loan has no installments, so its paid amount is unknown.
    loans = make_loans(loan0=(800.0, 600.0), loan2=(100.0, 100.0))
    result = previous_v2_features(previous, loans)
    first = result.loc[100]
    assert first["PREV_ACTIVE_COUNT"] == 2
    assert first["PREV_ACTIVE_REMAINING_DEBT_SUM"] == 400
    assert first["PREV_ACTIVE_REMAINING_DEBT_MAX"] == 400
    assert first["PREV_ACTIVE_REPAYMENT_RATIO_MEAN"] == pytest.approx(0.6)
    assert first["PREV_ACTIVE_INSTALMENT_PAYMENT_DIFF_MAX"] == 200
    assert first["PREV_ACTIVE_AMT_PAID_SUM"] == 600
    # The loan without installments leaves the ratio, instead of lowering it.
    assert first["PREV_ACTIVE_TOTAL_REPAYMENT_RATIO"] == pytest.approx(0.6)
    # A client whose only running loan has no installments has a count but no debt.
    assert result.loc[200, "PREV_ACTIVE_COUNT"] == 1
    assert np.isnan(result.loc[200, "PREV_ACTIVE_REMAINING_DEBT_SUM"])


def test_remaining_debt_is_negative_when_more_was_paid_than_credited() -> None:
    previous = make_previous({"DAYS_LAST_DUE": 365243, "AMT_CREDIT": 100.0})
    result = previous_v2_features(previous, make_loans(loan0=(130.0, 130.0)))
    assert result.loc[100, "PREV_ACTIVE_REMAINING_DEBT_SUM"] == -30


def test_total_repayment_ratio_is_missing_when_the_credit_is_zero() -> None:
    previous = make_previous({"DAYS_LAST_DUE": 365243, "AMT_CREDIT": 0.0})
    result = previous_v2_features(previous, make_loans(loan0=(10.0, 10.0)))
    assert np.isnan(result.loc[100, "PREV_ACTIVE_TOTAL_REPAYMENT_RATIO"])


def test_client_without_running_loan_has_a_zero_count() -> None:
    result = previous_v2_features(make_previous({}), NO_LOANS)
    assert result.loc[100, "PREV_ACTIVE_COUNT"] == 0
    assert np.isnan(result.loc[100, "PREV_ACTIVE_TOTAL_REPAYMENT_RATIO"])


def test_previous_windows_include_their_boundary_day() -> None:
    previous = make_previous(
        {"DAYS_DECISION": -180, "AMT_CREDIT": 10.0, "NAME_CONTRACT_TYPE": "Consumer loans"},
        {"DAYS_DECISION": -181, "AMT_CREDIT": 20.0},
        {"DAYS_DECISION": -361, "AMT_CREDIT": 30.0},
        {"DAYS_DECISION": -1080, "AMT_CREDIT": 40.0},
        {"DAYS_DECISION": -1081, "AMT_CREDIT": 50.0},
        {"SK_ID_CURR": 200, "DAYS_DECISION": -2000},
    )
    result = previous_v2_features(previous, NO_LOANS)
    assert result.loc[100, ["PREV_LAST6M_COUNT", "PREV_LAST12M_COUNT"]].tolist() == [1, 2]
    assert result.loc[100, ["PREV_LAST24M_COUNT", "PREV_LAST36M_COUNT"]].tolist() == [3, 4]
    assert result.loc[100, "PREV_LAST6M_AMT_CREDIT_SUM"] == 10
    assert result.loc[100, "PREV_LAST12M_AMT_CREDIT_SUM"] == 30
    assert result.loc[100, "PREV_LAST36M_AMT_CREDIT_SUM"] == 100
    assert result.loc[100, "PREV_LAST6M_TYPE_CONSUMER_MEAN"] == 1
    assert result.loc[100, "PREV_LAST12M_TYPE_CONSUMER_MEAN"] == 0.5
    # A client with history but none in the window has a zero count and missing amounts.
    assert result.loc[200, "PREV_LAST36M_COUNT"] == 0
    assert np.isnan(result.loc[200, "PREV_LAST36M_AMT_CREDIT_SUM"])


def test_previous_one_row_per_client_and_input_untouched() -> None:
    previous = make_previous({}, {"SK_ID_CURR": 300}, {"AMT_CREDIT": 0.0, "DAYS_LAST_DUE": 365243})
    before = previous.copy()
    result = previous_v2_features(previous, NO_LOANS)
    assert result.index.tolist() == [100, 300]
    assert result.columns.is_unique
    assert not np.isinf(result.to_numpy(dtype="float64")).any()
    pd.testing.assert_frame_equal(previous, before)


def test_bureau_windows_use_the_credit_day_and_skip_updates_after_the_application() -> None:
    bureau = make_bureau(
        {"DAYS_CREDIT": -180, "AMT_CREDIT_SUM": 10.0, "AMT_CREDIT_SUM_DEBT": 4.0},
        {"DAYS_CREDIT": -181, "AMT_CREDIT_SUM": 20.0, "AMT_CREDIT_SUM_DEBT": 0.0},
        {"DAYS_CREDIT": -400, "AMT_CREDIT_SUM": 40.0, "AMT_CREDIT_SUM_DEBT": 10.0},
        {"DAYS_CREDIT": -10, "DAYS_CREDIT_UPDATE": 5},
        {"SK_ID_CURR": 200, "DAYS_CREDIT": -5000},
    )
    balance = bureau_balance_features(make_balance({0: "01"}))
    result = bureau_window_features(bureau, balance)
    assert result.index.tolist() == [100, 200]
    assert result.loc[100, ["BUREAU_LAST6M_COUNT", "BUREAU_LAST12M_COUNT"]].tolist() == [1, 2]
    assert result.loc[100, "BUREAU_LAST24M_COUNT"] == 3
    assert result.loc[100, "BUREAU_LAST6M_AMT_CREDIT_SUM_SUM"] == 10
    assert result.loc[100, "BUREAU_LAST24M_AMT_CREDIT_SUM_SUM"] == 70
    assert result.loc[100, "BUREAU_LAST6M_DEBT_CREDIT_DIFF_MEAN"] == 6
    assert result.loc[100, "BUREAU_LAST6M_CREDIT_TO_DEBT_MEAN"] == 2.5
    # A zero debt gives no ratio.
    assert result.loc[100, "BUREAU_LAST12M_CREDIT_TO_DEBT_MEAN"] == 2.5
    assert result.loc[100, "BUREAU_LAST6M_STATUS_LATE_SHARE_MEAN"] == 0.5
    assert result.loc[100, "BUREAU_LAST6M_STATUS_ZERO_SHARE_MEAN"] == 0.5
    assert result.loc[200, "BUREAU_LAST36M_COUNT"] == 0
    assert np.isnan(result.loc[200, "BUREAU_LAST36M_AMT_CREDIT_SUM_SUM"])


def late_payments(*lateness: float | None, first_number: int = 1, **values: object) -> pd.DataFrame:
    """Build one installment per lateness, the newest first, due 30 days apart."""
    rows = []
    for position, late in enumerate(lateness):
        due = -30 * (position + 1)
        if late is None:
            paid = {"AMT_PAYMENT": np.nan, "DAYS_ENTRY_PAYMENT": np.nan}
        else:
            paid = {"DAYS_ENTRY_PAYMENT": due + late}
        rows.append(
            {
                "NUM_INSTALMENT_NUMBER": first_number + len(lateness) - position,
                "DAYS_INSTALMENT": due,
                **paid,
                **values,
            }
        )
    return make_payments(*rows)


def test_trend_is_the_slope_over_the_last_installments_newest_first() -> None:
    lateness = [*range(12), 100, 100]
    clients, _ = installments_v2_features(late_payments(*lateness))
    row = clients.loc[100]
    assert row["INSTAL_TREND_DAYS_LATE_12"] == pytest.approx(1)
    assert row["INSTAL_TREND_DAYS_LATE_24"] == pytest.approx(np.polyfit(range(14), lateness, 1)[0])
    assert row["INSTAL_TREND_OVERPAYMENT_12"] == 0
    assert {f"INSTAL_TREND_DAYS_LATE_{n}" for n in TREND_PERIODS} <= set(clients.columns)


def test_trend_skips_unpaid_installments_and_needs_two_points() -> None:
    payments = pd.concat(
        [
            late_payments(None, 5, 10),
            late_payments(3, SK_ID_CURR=200, SK_ID_PREV=2),
        ]
    )
    clients, _ = installments_v2_features(payments)
    # The newest installment is unpaid, so the slope uses ranks 1 and 2.
    assert clients.loc[100, "INSTAL_TREND_DAYS_LATE_12"] == pytest.approx(5)
    assert np.isnan(clients.loc[200, "INSTAL_TREND_DAYS_LATE_12"])


def test_overpayment_is_signed() -> None:
    payments = make_payments(
        {"NUM_INSTALMENT_NUMBER": 1, "DAYS_INSTALMENT": -60, "AMT_PAYMENT": 40.0},
        {"NUM_INSTALMENT_NUMBER": 2, "DAYS_INSTALMENT": -30, "AMT_PAYMENT": 60.0},
    )
    row = installments_v2_features(payments)[0].loc[100]
    assert row["INSTAL_LAST_LOAN_OVERPAYMENT_SUM"] == 0
    assert row["INSTAL_LAST_LOAN_OVERPAYMENT_MIN"] == -10
    assert row["INSTAL_LAST_LOAN_OVERPAYMENT_MAX"] == 10
    assert row["INSTAL_LAST_LOAN_OVERPAID_SHARE"] == 0.5


def test_last_loan_is_the_one_with_the_latest_installment() -> None:
    payments = make_payments(
        {"SK_ID_PREV": 1, "NUM_INSTALMENT_NUMBER": 1, "DAYS_INSTALMENT": -200},
        {"SK_ID_PREV": 1, "NUM_INSTALMENT_NUMBER": 2, "DAYS_INSTALMENT": -170},
        {"SK_ID_PREV": 2, "DAYS_INSTALMENT": -100, "DAYS_ENTRY_PAYMENT": -98},
        {
            "SK_ID_PREV": 2,
            "NUM_INSTALMENT_NUMBER": 2,
            "DAYS_INSTALMENT": -70,
            "DAYS_ENTRY_PAYMENT": -62,
        },
    )
    row = installments_v2_features(payments)[0].loc[100]
    assert row["INSTAL_LAST_LOAN_INSTALMENT_COUNT"] == 2
    assert row["INSTAL_LAST_LOAN_DAYS_LATE_SUM"] == 10
    assert row["INSTAL_LAST_LOAN_DAYS_LATE_MEAN"] == 5
    assert row["INSTAL_LAST_LOAN_DAYS_LATE_MAX"] == 8
    assert row["INSTAL_LAST_LOAN_DAYS_LATE_STD"] == pytest.approx(np.std([2, 8], ddof=1))
    assert row["INSTAL_LAST_LOAN_LATE_SHARE"] == 1


def test_last_loan_tie_goes_to_the_highest_loan_number() -> None:
    payments = make_payments(
        {"SK_ID_PREV": 1, "DAYS_ENTRY_PAYMENT": -90},
        {"SK_ID_PREV": 2, "DAYS_ENTRY_PAYMENT": -95},
    )
    row = installments_v2_features(payments)[0].loc[100]
    # Loan 2 paid 5 days late and loan 1 paid 10 days late.
    assert row["INSTAL_LAST_LOAN_DAYS_LATE_MAX"] == 5


def test_unpaid_last_loan_has_missing_lateness_and_the_late_share_ignores_it() -> None:
    row = installments_v2_features(late_payments(None, 4))[0].loc[100]
    assert row["INSTAL_LAST_LOAN_INSTALMENT_COUNT"] == 2
    assert row["INSTAL_LAST_LOAN_LATE_SHARE"] == 1
    assert row["INSTAL_LAST_LOAN_DAYS_LATE_SUM"] == 4


def test_loan_amounts_are_added_up_per_installment() -> None:
    payments = make_payments(
        {"SK_ID_PREV": 1, "AMT_PAYMENT": 20.0},
        {"SK_ID_PREV": 1, "AMT_PAYMENT": 30.0},
        {"SK_ID_PREV": 1, "NUM_INSTALMENT_NUMBER": 2, "AMT_PAYMENT": 50.0},
        {"SK_ID_PREV": 2, "AMT_PAYMENT": np.nan, "DAYS_ENTRY_PAYMENT": np.nan},
    )
    _, loans = installments_v2_features(payments)
    assert loans.loc[1, "LOAN_AMT_DUE"] == 100
    assert loans.loc[1, "LOAN_AMT_PAID"] == 100
    assert loans.loc[2, "LOAN_AMT_DUE"] == 50
    assert np.isnan(loans.loc[2, "LOAN_AMT_PAID"])


def test_installments_v2_one_row_per_client_and_input_untouched() -> None:
    payments = pd.concat([late_payments(1, 2), late_payments(3, SK_ID_CURR=300, SK_ID_PREV=3)])
    before = payments.copy()
    clients, loans = installments_v2_features(payments)
    assert clients.index.tolist() == [100, 300]
    assert clients.index.name == "SK_ID_CURR"
    assert loans.index.is_unique
    assert not np.isinf(clients.to_numpy(dtype="float64")).any()
    pd.testing.assert_frame_equal(payments, before)


def make_table(**rows: list) -> pd.DataFrame:
    """Build a table of ones with the given columns, one value per row."""
    size = len(next(iter(rows.values())))
    data = {column: [1.0] * size for column in CROSS_COLUMNS}
    return pd.DataFrame(data | rows)


def test_score_combinations_skip_missing_scores_except_the_product() -> None:
    table = make_table(
        EXT_SOURCE_1=[0.2, 0.2, 0.2],
        EXT_SOURCE_2=[0.4, 0.4, np.nan],
        EXT_SOURCE_3=[0.5, np.nan, np.nan],
    )
    result = cross_features(table)
    assert result.loc[0, "EXT_SOURCE_PRODUCT"] == pytest.approx(0.04)
    assert result.loc[0, "EXT_SOURCE_SPREAD"] == pytest.approx(0.3)
    assert result.loc[0, "EXT_SOURCE_STD"] == pytest.approx(np.std([0.2, 0.4, 0.5], ddof=1))
    assert np.isnan(result.loc[1, "EXT_SOURCE_PRODUCT"])
    assert result.loc[1, "EXT_SOURCE_MIN"] == pytest.approx(0.2)
    assert result.loc[1, "EXT_SOURCE_MAX"] == pytest.approx(0.4)
    assert np.isnan(result.loc[2, "EXT_SOURCE_STD"])
    assert result.loc[2, "EXT_SOURCE_MAX"] == pytest.approx(0.2)


def test_ratios_between_tables_and_safe_denominators() -> None:
    table = make_table(
        AMT_CREDIT=[100.0, 0.0],
        AMT_ANNUITY=[10.0, 0.0],
        AMT_INCOME_TOTAL=[150.0, 150.0],
        BUREAU_AMT_CREDIT_SUM_MEAN=[300.0, 300.0],
        PREV_APPROVED_AMT_CREDIT_MIN=[50.0, 50.0],
        INSTAL_AMT_PAID_MEAN=[20.0, 20.0],
        DAYS_EMPLOYED=[0.0, -10.0],
        BUREAU_DAYS_CREDIT_MEAN=[-100.0, -100.0],
        DAYS_BIRTH=[-10000.0, -10000.0],
    )
    result = cross_features(table)
    assert result.loc[0, "BUREAU_CREDIT_MEAN_TO_INCOME"] == 2
    assert result.loc[0, "PREV_APPROVED_CREDIT_MIN_TO_CURRENT"] == 0.5
    assert result.loc[0, "INSTAL_PAID_MEAN_TO_ANNUITY"] == 2
    assert result.loc[0, "BUREAU_CREDIT_DAYS_TO_BIRTH"] == 0.01
    assert np.isnan(result.loc[0, "BUREAU_CREDIT_DAYS_TO_EMPLOYED"])
    assert result.loc[1, "BUREAU_CREDIT_DAYS_TO_EMPLOYED"] == 10
    assert np.isnan(result.loc[1, "PREV_APPROVED_CREDIT_MIN_TO_CURRENT"])
    assert np.isnan(result.loc[1, "INSTAL_PAID_MEAN_TO_ANNUITY"])
    assert not np.isinf(result.to_numpy(dtype="float64")).any()
    assert result.index.equals(table.index)
    assert (result.dtypes == "float32").all()


def test_cross_features_name_the_missing_columns() -> None:
    with pytest.raises(ValueError, match="BUREAU_DAYS_CREDIT_MEAN"):
        cross_features(make_table(EXT_SOURCE_1=[0.1]).drop(columns="BUREAU_DAYS_CREDIT_MEAN"))
