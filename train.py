import pandas as pd
import numpy as np
import joblib

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

import xgboost as xgb

# ---------------------------
# Load Data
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

# ---------------------------
# Scale Data
# ---------------------------
scaler = MinMaxScaler()
data_scaled = scaler.fit_transform(data)

joblib.dump(scaler, "models/scaler.pkl")

# ---------------------------
# Create Sequences
# ---------------------------
def create_sequences(data, time_steps=10):
    X, y = [], []
    for i in range(len(data) - time_steps):
        X.append(data[i:i+time_steps])
        y.append(data[i+time_steps][0])
    return np.array(X), np.array(y)

X, y = create_sequences(data_scaled)

# ---------------------------
# Train LSTM
# ---------------------------
lstm_model = Sequential()
lstm_model.add(LSTM(64, input_shape=(X.shape[1], X.shape[2])))
lstm_model.add(Dense(32))
lstm_model.add(Dense(1))

lstm_model.compile(optimizer='adam', loss='mse')
lstm_model.fit(X, y, epochs=10, batch_size=32)

# Save LSTM
lstm_model.save("models/lstm_model.h5")

# ---------------------------
# Extract Features
# ---------------------------
lstm_features = lstm_model.predict(X)

# ---------------------------
# Train XGBoost
# ---------------------------
xgb_model = xgb.XGBRegressor()
xgb_model.fit(lstm_features, y)

# Save XGBoost
xgb_model.save_model("models/xgb_model.json")

print("✅ Models saved successfully")


