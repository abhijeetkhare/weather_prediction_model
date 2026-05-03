import pandas as pd
import numpy as np
import joblib

from tensorflow.keras.models import load_model
import xgboost as xgb

# ---------------------------
# Load Models
# ---------------------------
scaler = joblib.load("models/scaler.pkl")
lstm_model = load_model("models/lstm_model.h5")

xgb_model = xgb.XGBRegressor()
xgb_model.load_model("models/xgb_model.json")

# ---------------------------
# Prepare New Data
# ---------------------------
data = pd.read_csv("data/weatherHistory.csv")

data = data[[
    'Temperature (C)',
    'Humidity',
    'Wind Speed (km/h)',
    'Pressure (millibars)',
    'Visibility (km)'
]]

data = data.dropna()

data_scaled = scaler.transform(data)

# ---------------------------
# Create Sequences
# ---------------------------
def create_sequences(data, time_steps=10):
    X = []
    for i in range(len(data) - time_steps):
        X.append(data[i:i+time_steps])
    return np.array(X)

X = create_sequences(data_scaled)

# ---------------------------
# Predict
# ---------------------------
lstm_features = lstm_model.predict(X)
predictions = xgb_model.predict(lstm_features)

print("Predictions:", predictions[:10])