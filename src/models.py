"""Model training module."""

import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.tsa.arima.model import ARIMA
from catboost import CatBoostRegressor, Pool


class SARIMAXModel:
    """SARIMAX model wrapper."""

    def __init__(self, order=(0, 1, 2), seasonal_order=(1, 0, 1, 7)):
        self.order = order
        self.seasonal_order = seasonal_order
        self.model = None
        self.results = None

    def fit(self, y_train, X_train=None):
        if X_train is not None:
            self.model = sm.tsa.statespace.SARIMAX(
                y_train,
                exog=X_train,
                order=self.order,
                seasonal_order=self.seasonal_order,
                dynamic=False
            )
        else:
            self.model = sm.tsa.statespace.SARIMAX(
                y_train,
                order=self.order,
                seasonal_order=self.seasonal_order,
                dynamic=False
            )
        self.results = self.model.fit()
        return self.results

    def predict(self, steps, X_test=None):
        if X_test is not None:
            forecast = self.results.get_forecast(steps=steps, exog=X_test)
        else:
            forecast = self.results.get_forecast(steps=steps)
        return forecast.predicted_mean, forecast.conf_int()

    def get_summary(self):
        return self.results.summary()


class CatBoostModel:
    """CatBoost model wrapper."""

    def __init__(self, params=None):
        self.params = params or {
            'iterations': 150,
            'learning_rate': 0.05,
            'depth': 3,
            'l2_leaf_reg': 3,
            'random_seed': 42,
            'verbose': 50
        }
        self.cat_features = []
        self.model = None

    def set_cat_features(self, cat_features):
        self.cat_features = cat_features
        self.params['cat_features'] = cat_features

    def fit(self, X_train, y_train, X_test=None, y_test=None):
        self.model = CatBoostRegressor(**self.params)
        
        eval_set = None
        if X_test is not None and y_test is not None:
            eval_set = (X_test, y_test)

        self.model.fit(
            X_train,
            y_train,
            eval_set=eval_set,
            plot=True if eval_set else False
        )
        return self.model

    def predict(self, X):
        return self.model.predict(X)

    def get_feature_importance(self):
        return self.model.feature_importances_

    def plot_tree(self, tree_idx, X_train, y_train):
        feature_names = list(X_train.columns)
        train_pool = Pool(
            data=X_train,
            label=y_train,
            cat_features=self.cat_features,
            feature_names=feature_names
        )
        return self.model.plot_tree(tree_idx=tree_idx, pool=train_pool)


class ModelTrainer:
    """Main model trainer class."""

    def __init__(self):
        self.models = {}

    def train_sarimax(self, y_train, X_train=None, order=(0, 1, 2), seasonal_order=(1, 0, 1, 7)):
        model = SARIMAXModel(order=order, seasonal_order=seasonal_order)
        model.fit(y_train, X_train)
        self.models['SARIMAX'] = model
        return model

    def train_catboost(self, X_train, y_train, X_test=None, y_test=None, cat_features=None):
        model = CatBoostModel()
        if cat_features:
            model.set_cat_features(cat_features)
        model.fit(X_train, y_train, X_test, y_test)
        self.models['CatBoost'] = model
        return model

    def get_model(self, name):
        return self.models.get(name)
