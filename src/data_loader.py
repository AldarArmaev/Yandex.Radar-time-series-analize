"""Data loading module."""

import pandas as pd
from pathlib import Path


class DataLoader:
    """Class for loading and initial data processing."""

    def __init__(self, file_path: str, date_column: str = "Время", sep: str = ";"):
        self.file_path = Path(file_path)
        self.date_column = date_column
        self.sep = sep
        self.data = None

    def load(self, start_date: str | None = None) -> pd.DataFrame:
        if not self.file_path.exists():
            raise FileNotFoundError(f"File {self.file_path} not found")

        self.data = pd.read_csv(self.file_path, sep=self.sep)
        self.data[self.date_column] = self.data[self.date_column].str.split(" - ").str[0]
        self.data.set_index(self.date_column, inplace=True)
        self.data.index = pd.to_datetime(self.data.index)

        if start_date:
            self.data = self.data.loc[start_date::]

        return self.data

    def get_data(self) -> pd.DataFrame:
        if self.data is None:
            raise ValueError("Data not loaded. Call load() first.")
        return self.data
