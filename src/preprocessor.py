"""Data preprocessing module."""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import holidays


class DataPreprocessor:
    """Class for data preprocessing and feature engineering."""

    def __init__(self):
        self.scaler = StandardScaler()
        self.trend_scaler = StandardScaler()
        self.ru_holidays = None

    def add_time_features(self, data: pd.DataFrame) -> pd.DataFrame:
        data = data.copy()
        data['Year'] = data.index.year
        data['Month'] = data.index.month
        data['Day'] = data.index.day
        data['DayOfYear'] = data.index.dayofyear
        data['WeekOfYear'] = data.index.isocalendar().week.astype(int)
        data['DayOfWeek'] = data.index.dayofweek
        data['IsWeekend'] = (data['DayOfWeek'] >= 5).astype(int)
        return data

    def add_holiday_features(self, data: pd.DataFrame) -> pd.DataFrame:
        data = data.copy()
        years = data.index.year.unique()
        self.ru_holidays = holidays.RU(years=years)

        data['is_holiday'] = data.index.to_series().apply(
            lambda x: 1 if x in self.ru_holidays else 0
        )
        data['holiday_name'] = data.index.to_series().apply(
            lambda x: self.ru_holidays.get(x, None)
        )
        return data

    def add_holiday_weights(
        self, data: pd.DataFrame, holiday_weights: dict
    ) -> pd.DataFrame:
        data = data.copy()

        def get_weight(date, holiday_name):
            if date.month == 12 and date.day in [30, 31]:
                return 8
            if date.month == 1 and date.day == 1:
                return 10
            if holiday_name is None:
                return 0
            for holiday, weight in holiday_weights.items():
                if holiday in str(holiday_name):
                    return weight
            return 0

        data['holiday_weight'] = [
            get_weight(date, name)
            for date, name in zip(data.index, data['holiday_name'])
        ]
        return data

    def add_weekday_weights(
        self, data: pd.DataFrame, weekday_weights: dict
    ) -> pd.DataFrame:
        data = data.copy()
        data['weekday_weight'] = data['DayOfWeek'].map(weekday_weights)
        return data

    def add_one_hot_encoding(self, data: pd.DataFrame) -> pd.DataFrame:
        data = data.copy()
        day_names = data.index.day_name()
        one_hot_days = pd.get_dummies(day_names, prefix='Day').astype(int)
        data = pd.concat([data, one_hot_days], axis=1)
        return data

    def add_trigonometric_features(self, data: pd.DataFrame) -> pd.DataFrame:
        data = data.copy()

        def is_leap_year(year):
            return (year % 400 == 0) or (year % 100 != 0 and year % 4 == 0)

        data['Month_sin'] = np.sin(2 * np.pi * data['Month'] / 12)
        data['Month_cos'] = np.cos(2 * np.pi * data['Month'] / 12)

        data['days_in_month'] = data.index.days_in_month
        data['Day_sin'] = np.sin(2 * np.pi * data['Day'] / data['days_in_month'])
        data['Day_cos'] = np.cos(2 * np.pi * data['Day'] / data['days_in_month'])

        days_in_year = np.where(
            data['Year'].apply(is_leap_year), 366, 365
        )
        data['DayOfYear_sin'] = np.sin(2 * np.pi * data['DayOfYear'] / days_in_year)
        data['DayOfYear_cos'] = np.cos(2 * np.pi * data['DayOfYear'] / days_in_year)

        data['WeekOfYear_sin'] = np.sin(2 * np.pi * data['WeekOfYear'] / 52)
        data['WeekOfYear_cos'] = np.cos(2 * np.pi * data['WeekOfYear'] / 52)

        return data

    def add_lag_features(self, data: pd.DataFrame, lags: list[int]) -> pd.DataFrame:
        data = data.copy()
        for lag in lags:
            data[f'Views_lag_{lag}'] = data['Views'].shift(lag)
        return data

    def add_trend_feature(
        self, data: pd.DataFrame, trend_series: pd.Series, split_ratio: float = 0.85
    ) -> pd.DataFrame:
        data = data.copy()
        trend_aligned = trend_series.reindex(data.index)
        data['trend'] = trend_aligned.interpolate(method='linear').bfill().ffill()

        split_pos = int(len(data) * split_ratio)
        train_trend = data['trend'].iloc[:split_pos].dropna()

        if len(train_trend) >= 2:
            x_fit = np.arange(len(train_trend))
            slope, intercept, _, _, _ = np.polyfit(x_fit, train_trend.values, 1)
            num_test = len(data) - split_pos
            x_extrap = np.arange(len(train_trend), len(train_trend) + num_test)
            data.loc[data.index[split_pos:], 'trend'] = intercept + slope * x_extrap

        data['trend'] = data['trend'].ffill().bfill().fillna(0)

        train_trend_values = data['trend'].iloc[:split_pos].values.reshape(-1, 1)
        test_trend_values = data['trend'].iloc[split_pos:].values.reshape(-1, 1)

        data.iloc[:split_pos, data.columns.get_loc('trend')] = (
            self.trend_scaler.fit_transform(train_trend_values).flatten()
        )
        if len(test_trend_values) > 0:
            data.iloc[split_pos:, data.columns.get_loc('trend')] = (
                self.trend_scaler.transform(test_trend_values).flatten()
            )

        return data

    def scale_target(
        self, data: pd.DataFrame, target_col: str = 'Views', split_ratio: float = 0.85
    ) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
        data = data.copy()
        split_pos = int(len(data) * split_ratio)

        train_data = data.iloc[:split_pos]
        test_data = data.iloc[split_pos:]

        train_scaled = self.scaler.fit_transform(train_data[[target_col]])
        test_scaled = self.scaler.transform(test_data[[target_col]])

        data.loc[data.index[:split_pos], f'{target_col}_normalized'] = train_scaled.flatten()
        data.loc[data.index[split_pos:], f'{target_col}_normalized'] = test_scaled.flatten()

        y_train = data[f'{target_col}_normalized'].iloc[:split_pos]
        y_test = data[f'{target_col}_normalized'].iloc[split_pos:]

        return data, y_train, y_test

    def get_scaler(self):
        return self.scaler

    def get_trend_scaler(self):
        return self.trend_scaler
