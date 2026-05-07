# Sales Forecasting System

This repository contains a production-ready, end-to-end time series forecasting system for state-level sales data. It includes data preprocessing, training and evaluating multiple forecasting models, and deploying the best-performing model for each state via a REST API.

## Project Architecture

The project is structured into three main components:
1. **Data Processing & Feature Engineering**: Handles missing values, generates lag features, and computes rolling statistics to prepare time-series data for modeling.
2. **Model Training Pipeline**: Evaluates multiple models (ARIMA, Prophet, XGBoost, LSTM) for each state independently. It selects the best model based on the Root Mean Squared Error (RMSE) on a validation set (last 8 weeks) and saves the best model for inference.
3. **FastAPI Application**: A REST API that serves the forecasts, automatically loading the correct best model for the requested state.

## Directory Structure

```
├── api/
│   ├── main.py                # FastAPI application entry point
│   └── schemas.py             # Pydantic models for request/response validation
├── src/
│   ├── models/                # Implementation of individual forecasting models
│   │   ├── arima_model.py
│   │   ├── lstm_model.py
│   │   ├── prophet_model.py
│   │   └── xgboost_model.py
│   ├── data_processor.py      # Data loading, cleaning, and feature engineering
│   └── train_pipeline.py      # Script to train, evaluate, and save best models
├── saved_models/              # Directory where trained models (.pkl) and metadata are stored
├── requirements.txt           # Python dependencies
├── Forecasting Case- Study.xlsx # Raw data file
└── README.md                  # This documentation
```

## Setup & Installation

1. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

2. **Install the dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Training the Models

Before running the API, you need to train the models to generate the `saved_models` directory. The pipeline will automatically select the best model for each state and save it.

Run the training pipeline from the project root:
```bash
python src/train_pipeline.py
```
*Note: Make sure `Forecasting Case- Study.xlsx` is present in the project root.*

### 2. Running the API

Once the models are trained and saved, you can start the FastAPI application:

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at `http://127.0.0.1:8000`.

### 3. API Endpoints

- **Interactive API Documentation:** Navigate to `http://127.0.0.1:8000/docs` (Swagger UI) or `/redoc`.
- **Get Forecast:**
  - **Endpoint:** `GET /forecast/{state}?steps={steps}`
  - **Description:** Returns the sales forecast for the specified state. The default number of steps (days) is 56.
  - **Example Request:**
    ```bash
    curl -X 'GET' 'http://127.0.0.1:8000/forecast/California?steps=14' -H 'accept: application/json'
    ```
  - **Example Response:**
    ```json
    {
      "state": "California",
      "model_used": "XGBoost",
      "forecast": [120.5, 125.2, 130.1, ...]
    }
    ```

## Models Implemented

- **ARIMA:** A classical statistical model for time series forecasting.
- **Prophet:** Developed by Meta, effective for time series with strong seasonal effects and holidays.
- **XGBoost:** A gradient boosting framework that uses engineered features (lags, rolling means, dates) to forecast.
- **LSTM (Long Short-Term Memory):** A deep learning recurrent neural network model suitable for capturing complex sequential patterns.
