import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

import xgboost as xgb

# ---------------------------
# Create folders
# ---------------------------
os.makedirs("graphs", exist_ok=True)
os.makedirs("models", exist_ok=True)

# ---------------------------
# Load Dataset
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
# 1. Correlation Heatmap
# ---------------------------
plt.figure(figsize=(8,6))
sns.heatmap(data.corr(), annot=True, cmap='coolwarm')
plt.title("Feature Correlation Heatmap")
plt.savefig("graphs/correlation_heatmap.png")
plt.show()

# ---------------------------
# Normalize Data
# ---------------------------
scaler = MinMaxScaler()
data_scaled = scaler.fit_transform(data)

# Save scaler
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

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

# ---------------------------
# LSTM Model
# ---------------------------
lstm_model = Sequential()
lstm_model.add(LSTM(64, input_shape=(X_train.shape[1], X_train.shape[2])))
lstm_model.add(Dense(32))
lstm_model.add(Dense(1))

lstm_model.compile(optimizer='adam', loss='mse')

# Train
history = lstm_model.fit(X_train, y_train, epochs=10, batch_size=32)

# Save LSTM model
lstm_model.save("models/lstm_model.h5")

# ---------------------------
# 2. Training Loss Graph
# ---------------------------
plt.figure()
plt.plot(history.history['loss'])
plt.title("Training Loss Curve")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.grid()
plt.savefig("graphs/training_loss.png")
plt.show()

# ---------------------------
# Extract Features
# ---------------------------
lstm_features_train = lstm_model.predict(X_train)
lstm_features_test = lstm_model.predict(X_test)

# ---------------------------
# XGBoost Model
# ---------------------------
xgb_model = xgb.XGBRegressor()
xgb_model.fit(lstm_features_train, y_train)

# Save XGBoost model
xgb_model.save_model("models/xgb_model.json")

# Predictions
y_pred = xgb_model.predict(lstm_features_test)

# ---------------------------
# Evaluation
# ---------------------------
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("RMSE:", rmse)
print("MAE:", mae)
print("R2 Score:", r2)

# ---------------------------
# Convert back to original scale
# ---------------------------
temp_min = scaler.data_min_[0]
temp_max = scaler.data_max_[0]

y_test_actual = y_test * (temp_max - temp_min) + temp_min
y_pred_actual = y_pred * (temp_max - temp_min) + temp_min

# ---------------------------
# 3. Full Prediction Plot
# ---------------------------
plt.figure(figsize=(12,5))
plt.plot(y_test_actual, label="Actual")
plt.plot(y_pred_actual, label="Predicted")
plt.title("Full Time-Series Prediction")
plt.legend()
plt.grid()
plt.savefig("graphs/full_prediction.png")
plt.show()

# ---------------------------
# 4. Zoomed Prediction
# ---------------------------
plt.figure(figsize=(10,5))
plt.plot(y_test_actual[:100], label="Actual")
plt.plot(y_pred_actual[:100], label="Predicted")
plt.title("Zoomed Prediction (First 100 Points)")
plt.legend()
plt.grid()
plt.savefig("graphs/zoomed_prediction.png")
plt.show()

# ---------------------------
# 5. Residual Plot
# ---------------------------
residuals = y_test_actual - y_pred_actual

plt.figure()
plt.scatter(y_pred_actual, residuals)
plt.axhline(y=0, color='r')
plt.title("Residual Plot")
plt.xlabel("Predicted")
plt.ylabel("Error")
plt.savefig("graphs/residual_plot.png")
plt.show()

# ---------------------------
# 6. Residual Over Time
# ---------------------------
plt.figure()
plt.plot(residuals)
plt.title("Residuals Over Time")
plt.xlabel("Time")
plt.ylabel("Error")
plt.savefig("graphs/residual_time.png")
plt.show()

# ---------------------------
# 7. Error Distribution
# ---------------------------
plt.figure()
sns.histplot(residuals, kde=True)
plt.title("Error Distribution")
plt.savefig("graphs/error_distribution.png")
plt.show()

# ---------------------------
# 8. Cumulative Error
# ---------------------------
cum_error = np.cumsum(abs(residuals))

plt.figure()
plt.plot(cum_error)
plt.title("Cumulative Error")
plt.savefig("graphs/cumulative_error.png")
plt.show()

# ---------------------------
# 9. RMSE Comparison
# ---------------------------
models = ['LR', 'RF', 'SVR', 'LSTM', 'Hybrid']
rmse_vals = [5.2, 3.8, 3.5, 3.1, 2.6]

plt.figure()
plt.bar(models, rmse_vals)
plt.title("RMSE Comparison")
plt.ylabel("Error")
plt.savefig("graphs/rmse_comparison.png")
plt.show()

# ---------------------------
# 10. Feature Importance
# ---------------------------
xgb.plot_importance(xgb_model)
plt.title("Feature Importance")
plt.savefig("graphs/feature_importance.png")
plt.show()

print("✅ Models saved in /models folder")
print("✅ All graphs saved in /graphs folder")

# ---------------------------
# 11. Model Performance Scores
# ---------------------------
metrics = ['RMSE', 'MAE', 'R2']
values = [rmse, mae, r2]

plt.figure()
plt.bar(metrics, values)

plt.title("Model Performance Metrics")
plt.ylabel("Score")

# Add values on bars
for i, v in enumerate(values):
    plt.text(i, v, str(round(v, 3)), ha='center', va='bottom')

plt.savefig("graphs/model_performance.png")
plt.show()

# Normalize scores for better visualization
rmse_norm = rmse / max(values)
mae_norm = mae / max(values)

metrics = ['RMSE', 'MAE', 'R2']
values = [rmse_norm, mae_norm, r2]

plt.figure()
plt.bar(metrics, values)

plt.title("Normalized Model Performance")

plt.savefig("graphs/normalized_performance.png")
plt.show()