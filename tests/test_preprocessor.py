"""Tests for preprocessor module."""

import pytest
import pandas as pd
import numpy as np
from src.preprocessor import DataPreprocessor


class TestDataPreprocessor:
    """Test cases for DataPreprocessor class."""

    def setup_method(self):
        self.preprocessor = DataPreprocessor()
        dates = pd.date_range('2023-01-01', periods=100, freq='D')
        self.data = pd.DataFrame({'Views': np.random.randint(100, 1000, 100)}, index=dates)

    def test_add_time_features(self):
        result = self.preprocessor.add_time_features(self.data)
        assert 'Year' in result.columns
        assert 'Month' in result.columns
        assert 'Day' in result.columns
        assert 'DayOfWeek' in result.columns

    def test_add_holiday_features(self):
        result = self.preprocessor.add_holiday_features(self.data)
        assert 'is_holiday' in result.columns
        assert 'holiday_name' in result.columns

    def test_add_lag_features(self):
        result = self.preprocessor.add_lag_features(self.data, [7])
        assert 'Views_lag_7' in result.columns
        assert result['Views_lag_7'].iloc[:7].isna().all()

    def test_scale_target(self):
        data, y_train, y_test = self.preprocessor.scale_target(self.data, split_ratio=0.8)
        assert len(y_train) == 80
        assert len(y_test) == 20
