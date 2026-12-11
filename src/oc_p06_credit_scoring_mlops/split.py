"""Fixed stratified holdout split."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from oc_p06_credit_scoring_mlops.config import SEED


def assign_holdout(
    client_ids: pd.Series, target: pd.Series, test_size: float = 0.2, seed: int = SEED
) -> pd.Series:
    """Return the boolean IS_HOLDOUT flag of a stratified split."""
    if not client_ids.index.equals(target.index):
        raise ValueError("client_ids and target must share the same index")
    if client_ids.duplicated().any():
        raise ValueError("client_ids holds duplicates")
    if target.isna().any():
        raise ValueError("target holds missing values")

    # Splitting in client id order makes the result independent of the row order.
    order = np.argsort(client_ids.to_numpy())
    _, holdout = train_test_split(
        order, test_size=test_size, random_state=seed, stratify=target.to_numpy()[order]
    )
    flags = np.zeros(len(client_ids), dtype=bool)
    flags[holdout] = True
    return pd.Series(flags, index=client_ids.index, name="IS_HOLDOUT")
