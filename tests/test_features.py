import numpy as np
import pandas as pd
import pytest

from oc_p06_credit_scoring_mlops.features import (
    APPLICATION_COLUMNS,
    BUREAU_REQUEST_COLUMNS,
    DOCUMENT_COLUMNS,
    HOUSING_COLUMNS,
    SCORE_COLUMNS,
    application_features,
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
