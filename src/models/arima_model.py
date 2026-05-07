import pickle
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from .base import BaseForecastingModel
import warnings

warnings.filterwarnings("ignore")

class ARIMAModel(BaseForecastingModel):
    def __init__(self):
        super().__init__("ARIMA")
        self.order = (1, 1, 1)
        self.seasonal_order = (1, 1, 1, 7) # Weekly seasonality

    def train(self, train_df, target_col='Sales', date_col='Date'):
        # ARIMA typically expects a time series index
        ts_data = train_df.set_index(date_col)[target_col]
        self.model = SARIMAX(ts_data, order=self.order, seasonal_order=self.seasonal_order, enforce_stationarity=False, enforce_invertibility=False)
        self.model_fit = self.model.fit(disp=False)
        return self

    def predict(self, test_df, date_col='Date'):
        # Predict over the test dataframe's date range
        steps = len(test_df)
        forecast = self.model_fit.forecast(steps=steps)
        return forecast.values

    def forecast(self, steps: int):
        forecast = self.model_fit.forecast(steps=steps)
        return forecast.values

    def save(self, filepath: str):
        with open(filepath, 'wb') as f:
            pickle.dump(self.model_fit, f)

    def load(self, filepath: str):
        with open(filepath, 'rb') as f:
            self.model_fit = pickle.load(f)
