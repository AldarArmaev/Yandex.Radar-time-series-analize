"""Utility functions."""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


def inverse_transform_series(series: pd.Series, scaler: StandardScaler) -> pd.Series:
    """Inverse transform a scaled time series."""
    return pd.Series(
        scaler.inverse_transform(series.values.reshape(-1, 1)).flatten(),
        index=series.index,
    )
