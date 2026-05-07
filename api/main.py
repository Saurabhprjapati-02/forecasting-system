import os
import sys
from fastapi import FastAPI, HTTPException
from api.schemas import ForecastRequest, ForecastResponse

# Add src to path to import models
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
from models.arima_model import ARIMAModel
from models.prophet_model import ProphetModel
from models.xgboost_model import XGBoostModel
from models.lstm_model import LSTMModel

app = FastAPI(title="Sales Forecasting API", description="API for predicting state-level sales")

MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', 'saved_models')

def load_model_for_state(state: str):
    model_type_path = os.path.join(MODELS_DIR, f"{state}_model_type.txt")
    model_path = os.path.join(MODELS_DIR, f"{state}_best_model.pkl")
    
    if not os.path.exists(model_type_path) or not os.path.exists(model_path):
        raise FileNotFoundError(f"Model for state '{state}' not found. Please train models first.")
        
    with open(model_type_path, "r") as f:
        model_type = f.read().strip()
        
    if model_type == "ARIMA":
        model = ARIMAModel()
    elif model_type == "Prophet":
        model = ProphetModel()
    elif model_type == "XGBoost":
        model = XGBoostModel()
    elif model_type == "LSTM":
        model = LSTMModel()
    else:
        raise ValueError(f"Unknown model type: {model_type}")
        
    model.load(model_path)
    return model, model_type

@app.get("/forecast/{state}", response_model=ForecastResponse)
def get_forecast(state: str, steps: int = 56):
    """
    Get forecast for a specific state.
    Default steps is 56 (8 weeks * 7 days).
    """
    try:
        model, model_type = load_model_for_state(state)
        
        forecast_values = model.forecast(steps=steps)
        
        return ForecastResponse(
            state=state,
            model_used=model_type,
            forecast=forecast_values.tolist() if hasattr(forecast_values, 'tolist') else list(forecast_values)
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
