import pickle
import pandas as pd
from prophet import Prophet
from .base import BaseForecastingModel

class ProphetModel(BaseForecastingModel):
    def __init__(self):
        super().__init__("Prophet")
        self.model = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)

    def train(self, train_df, target_col='Sales', date_col='Date'):
        # Prophet expects columns 'ds' and 'y'
        prophet_df = train_df[[date_col, target_col]].rename(columns={date_col: 'ds', target_col: 'y'})
        self.model.fit(prophet_df)
        return self

    def predict(self, test_df, date_col='Date'):
        # Create future dataframe based on test_df
        future = test_df[[date_col]].rename(columns={date_col: 'ds'})
        forecast = self.model.predict(future)
        return forecast['yhat'].values

    def forecast(self, steps: int):
        future = self.model.make_future_dataframe(periods=steps, freq='D')
        forecast = self.model.predict(future)
        return forecast['yhat'].values[-steps:]

    def save(self, filepath: str):
        with open(filepath, 'wb') as f:
            pickle.dump(self.model, f)

    def load(self, filepath: str):
        with open(filepath, 'rb') as f:
            self.model = pickle.load(f)
