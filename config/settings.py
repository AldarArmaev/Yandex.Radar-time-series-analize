"""Configuration settings for the Yandex Radar project."""

# Data paths
DATA_PATH = "YandexAndGoogle.csv"
TRAIN_TEST_SPLIT_RATIO = 0.85

# Date configuration
START_DATE = "2023-07-09"

# Holiday weights
HOLIDAY_WEIGHTS = {
    'Новый год': 10,
    'Новогодние каникулы': 9,
    'Рождество Христово': 8,
    'День защитника Отечества': 7,
    'Международный женский день': 6,
    'Праздник Весны и Труда': 5,
    'День Победы': 4,
    'День России': 3,
    'День народного единства': 2
}

# Weekday weights
WEEKDAY_WEIGHTS = {
    0: 0.1,
    1: 0.2,
    2: 0.3,
    3: 0.4,
    4: 0.5,
    5: 0.8,
    6: 0.9
}

# Model parameters
CATBOOST_PARAMS = {
    'iterations': 150,
    'learning_rate': 0.05,
    'depth': 3,
    'l2_leaf_reg': 3,
    'random_seed': 42,
    'verbose': 50
}

SARIMAX_PARAMS = {
    'order': (0, 1, 2),
    'seasonal_order': (1, 0, 1, 7)
}

# Feature columns
BASE_COLUMNS = [
    'Year',
    'Month',
    'Day',
    'trend',
    'DayOfYear',
    'DayOfWeek',
    'IsWeekend',
    'is_holiday',
    'holiday_weight',
    'Day_Monday',
    'Day_Tuesday',
    'Day_Wednesday',
    'Day_Thursday',
    'Day_Saturday',
    'Day_Sunday',
]

LAG_COLUMNS = [
    'Views_lag_365'
]

TRIG_COLUMNS = [
    'Month_sin',
    'Month_cos',
    'Day_sin',
    'Day_cos',
    'DayOfYear_sin',
    'DayOfYear_cos',
    'WeekOfYear_sin',
    'WeekOfYear_cos'
]
