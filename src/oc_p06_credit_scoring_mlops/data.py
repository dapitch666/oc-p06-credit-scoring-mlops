"""Memory-conscious reading of the raw Home Credit tables."""

from collections.abc import Sequence

import pandas as pd

from oc_p06_credit_scoring_mlops.config import raw_dir


def downcast(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with the smallest integers, float32 floats and categorical text."""
    result = df.copy()
    for column, dtype in df.dtypes.items():
        if pd.api.types.is_integer_dtype(dtype):
            result[column] = pd.to_numeric(df[column], downcast="integer")
        elif pd.api.types.is_float_dtype(dtype):
            result[column] = df[column].astype("float32")
        elif isinstance(dtype, pd.StringDtype) or pd.api.types.is_object_dtype(dtype):
            result[column] = df[column].astype("category")
    return result


def read_table(
    name: str,
    columns: Sequence[str],
    ids: pd.Index | None = None,
    id_column: str = "SK_ID_CURR",
) -> pd.DataFrame:
    """Read the selected columns of a raw table, optionally for some clients only."""
    usecols = list(columns)
    if ids is not None and id_column not in usecols:
        usecols.append(id_column)
    df = pd.read_csv(raw_dir() / f"{name}.csv", engine="pyarrow", usecols=usecols)
    if ids is not None:
        df = df[df[id_column].isin(ids)].reset_index(drop=True)
    return downcast(df[list(columns)])
