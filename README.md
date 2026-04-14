# Yandex Radar Project

Time series analysis and forecasting project for Yandex and Google traffic data.

## Project Structure

```
/workspace
├── config/              # Configuration files
│   ├── __init__.py
│   └── settings.py      # Project settings and parameters
├── src/                 # Source code
│   ├── __init__.py
│   ├── data_loader.py   # Data loading module
│   ├── preprocessor.py  # Data preprocessing
│   ├── feature_engineer.py  # Feature engineering
│   ├── models.py        # Model implementations
│   ├── evaluators.py    # Model evaluation
│   └── utils.py         # Utility functions
├── tests/               # Unit tests
│   ├── __init__.py
│   └── test_preprocessor.py
├── notebooks/           # Jupyter notebooks
│   └── main_pipeline.ipynb
├── requirements.txt     # Python dependencies
└── README.md           # This file
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Running the Pipeline

Open the Jupyter notebook:
```bash
jupyter notebook notebooks/main_pipeline.ipynb
```

### Running Tests

```bash
pytest tests/
```

## Key Features

- **Data Loading**: Clean and structured data loading with date parsing
- **Preprocessing**: Time features, holiday features, lag features
- **Feature Engineering**: Trigonometric features, one-hot encoding
- **Models**: SARIMAX and CatBoost implementations
- **Evaluation**: Comprehensive metrics (MAE, RMSE, MAPE, R2)

## Code Standards

This project follows PEP 8 standards:
- Type hints for all functions
- Docstrings for classes and methods
- Consistent naming conventions (snake_case)
- Proper error handling
- Modular architecture

## Configuration

Edit `config/settings.py` to customize:
- Data paths
- Holiday weights
- Model parameters
- Feature columns
