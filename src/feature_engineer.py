"""Feature engineering module."""

import pandas as pd
import numpy as np


class FeatureEngineer:
    """Class for feature selection and preparation."""

    def __init__(self):
        self.selected_features = None

    def select_features(
        self,
        data: pd.DataFrame,
        columns: list[str],
        max_lag: int = 365,
        split_ratio: float = 0.85,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        split_pos = int(len(data) * split_ratio)
        X_train = data.iloc[max_lag:split_pos][columns]
        X_test = data.iloc[split_pos:][columns]
        return X_train, X_test

    def prepare_catboost_features(
        self,
        cat_features_list: list[str],
    ) -> list[str]:
        self.selected_features = cat_features_list
        return cat_features_list
