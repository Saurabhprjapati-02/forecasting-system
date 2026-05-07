from abc import ABC, abstractmethod

class BaseForecastingModel(ABC):
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.model = None

    @abstractmethod
    def train(self, train_df, target_col='Sales', date_col='Date'):
        """Train the model on the provided dataframe."""
        pass

    @abstractmethod
    def predict(self, test_df, date_col='Date'):
        """Generate predictions for the test dataframe."""
        pass

    @abstractmethod
    def forecast(self, steps: int):
        """Forecast n steps into the future."""
        pass

    @abstractmethod
    def save(self, filepath: str):
        """Save the model to disk."""
        pass

    @abstractmethod
    def load(self, filepath: str):
        """Load the model from disk."""
        pass
