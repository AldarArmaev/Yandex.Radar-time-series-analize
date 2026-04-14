"""Model evaluation module."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy import stats
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox


def mean_absolute_percentage_error_robust(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


class ModelEvaluator:
    """Class for model evaluation and diagnostics."""

    def __init__(self):
        self.results = {}

    def calculate_metrics(self, y_true, y_pred, scaler=None):
        if scaler is not None:
            y_true_orig = scaler.inverse_transform(y_true.values.reshape(-1, 1)).flatten()
            y_pred_orig = scaler.inverse_transform(y_pred.values.reshape(-1, 1)).flatten()
        else:
            y_true_orig = y_true
            y_pred_orig = y_pred

        mae = mean_absolute_error(y_true_orig, y_pred_orig)
        rmse = np.sqrt(mean_squared_error(y_true_orig, y_pred_orig))
        mape = mean_absolute_percentage_error_robust(y_true_orig, y_pred_orig)
        r2 = r2_score(y_true_orig, y_pred_orig)

        return {'MAE': mae, 'RMSE': rmse, 'MAPE': mape, 'R2': r2}

    def plot_forecast(self, forecast, y_train, y_test, title, confidence_intervals=None, scaler=None):
        plt.figure(figsize=(18, 12))

        if scaler is not None:
            y_train_orig = self._inverse_transform(y_train, scaler)
            y_test_orig = self._inverse_transform(y_test, scaler)
            forecast_orig = self._inverse_transform(forecast, scaler)

            if confidence_intervals is not None:
                conf_int_lower_orig = self._inverse_transform(confidence_intervals.iloc[:, 0], scaler)
                conf_int_upper_orig = self._inverse_transform(confidence_intervals.iloc[:, 1], scaler)
        else:
            y_train_orig, y_test_orig, forecast_orig = y_train, y_test, forecast
            if confidence_intervals is not None:
                conf_int_lower_orig = confidence_intervals.iloc[:, 0]
                conf_int_upper_orig = confidence_intervals.iloc[:, 1]

        plt.plot(y_train_orig.index, y_train_orig, label='Факт (train)', color='blue')
        plt.plot(y_test_orig.index, y_test_orig, label='Факт (test)', color='red')
        plt.plot(forecast_orig.index, forecast_orig, label='Прогноз', color='green')

        if confidence_intervals is not None:
            plt.fill_between(
                confidence_intervals.index,
                conf_int_lower_orig,
                conf_int_upper_orig,
                color='gray', alpha=0.2, label='95% CI'
            )

        plt.title(f'{title} (исходный масштаб)')
        plt.legend()
        plt.grid(True)
        plt.show()

    def _inverse_transform(self, series, scaler):
        return pd.Series(
            scaler.inverse_transform(series.values.reshape(-1, 1)).flatten(),
            index=series.index,
        )

    def adf_test(self, series, name):
        result = adfuller(series.dropna())
        return {
            'name': name,
            'ADF Statistic': result[0],
            'p-value': result[1],
            'Critical Values': result[4]
        }

    def ljung_box_test(self, series, lags=[10]):
        results = []
        for lag in lags:
            lb_test = acorr_ljungbox(series.dropna(), lags=[lag], return_df=True)
            results.append({
                'lag': lag,
                'Q-statistic': lb_test['lb_stat'].values[0],
                'p-value': lb_test['lb_pvalue'].values[0]
            })
        return results

    def shapiro_test(self, series):
        stat, p_value = stats.shapiro(series.dropna())
        return {'statistic': stat, 'p-value': p_value}
