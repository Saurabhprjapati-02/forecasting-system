import os
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from data_processor import DataProcessor
from models.arima_model import ARIMAModel
from models.prophet_model import ProphetModel
from models.xgboost_model import XGBoostModel
from models.lstm_model import LSTMModel

def evaluate_model(actual, predicted):
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    return mae, rmse

def train_and_select_best_model(data_path="data/Forecasting Case- Study.xlsx", models_dir="saved_models"):
    os.makedirs(models_dir, exist_ok=True)
    
    processor = DataProcessor(data_path)
    try:
        raw_df = processor.load_data()
    except Exception as e:
        print(f"Failed to load data: {e}")
        return
        
    df = processor.preprocess_and_feature_engineer(raw_df)
    
    states = df['State'].unique()
    
    for state in states:
        print(f"--- Training models for State: {state} ---")
        state_df = df[df['State'] == state].sort_values('Date')
        
        # Time series split: Last 8 weeks (56 days) for validation
        train_size = len(state_df) - 56
        if train_size <= 0:
            print(f"Not enough data for state {state}")
            continue
            
        train_df = state_df.iloc[:train_size]
        val_df = state_df.iloc[train_size:]
        
        models = [
            ARIMAModel(),
            ProphetModel(),
            XGBoostModel(),
            LSTMModel()
        ]
        
        best_model = None
        best_rmse = float('inf')
        
        for model in models:
            print(f"Training {model.model_name}...")
            try:
                model.train(train_df)
                predictions = model.predict(val_df)
                
                # Ensure predictions match length
                if len(predictions) != len(val_df):
                    predictions = predictions[:len(val_df)]
                
                mae, rmse = evaluate_model(val_df['Sales'], predictions)
                print(f"{model.model_name} - MAE: {mae:.2f}, RMSE: {rmse:.2f}")
                
                if rmse < best_rmse:
                    best_rmse = rmse
                    best_model = model
            except Exception as e:
                print(f"Error training {model.model_name}: {e}")
                
        if best_model:
            print(f"Best model for {state}: {best_model.model_name} (RMSE: {best_rmse:.2f})")
            model_path = os.path.join(models_dir, f"{state}_best_model.pkl")
            
            # Re-train on full data
            best_model.train(state_df)
            best_model.save(model_path)
            
            # Save metadata about which model type it is
            with open(os.path.join(models_dir, f"{state}_model_type.txt"), "w") as f:
                f.write(best_model.model_name)

if __name__ == "__main__":
    train_and_select_best_model(data_path="Forecasting Case- Study.xlsx")
