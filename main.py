# main.py
from data_pipeline import load_bitcoin_data, preprocess_data
from model import build_model, train_model
from evaluation import evaluate_model
from visualize import plot_training, plot_predictions, plot_future_forecast
import numpy as np
import pandas as pd

# --- 1. Load & preprocess ---
btc = load_bitcoin_data()
X_train, X_test, y_train, y_test, scaler = preprocess_data(btc)

# --- 2. Build model ---
model_type = "CNN_LSTM"   # chọn: LSTM, GRU, RNN, CNN_LSTM
model = build_model(model_type=model_type)
history = train_model(model, X_train, y_train)

# --- 3. Predict ---
pred_test_scaled = model.predict(X_test)
pred_test = scaler.inverse_transform(pred_test_scaled.reshape(-1, 1)).reshape(pred_test_scaled.shape)
y_test_true = scaler.inverse_transform(y_test.reshape(-1, 1)).reshape(y_test.shape)

# --- 4. Evaluate ---
y_true_eval = y_test_true.reshape(y_test_true.shape[0], -1)
pred_eval = pred_test.reshape(pred_test.shape[0], -1)
evaluate_model(y_true_eval, pred_eval)



# --- 5. Visualization ---
plot_training(history, model_type)
plot_predictions(y_test_true, pred_test, btc.index, model_type)

# --- 6. Forecast future 30 days ---
look_back = 60
forecast_horizon = 30
last_60 = scaler.transform(btc[['Close']])[-look_back:]
last_60 = np.expand_dims(last_60, axis=0)
future_scaled = model.predict(last_60)
future_close = scaler.inverse_transform(future_scaled).flatten()

future_dates = pd.date_range(start=btc.index[-1] + pd.Timedelta(days=1), periods=forecast_horizon)
pct_change = np.random.normal(loc=0, scale=0.01, size=forecast_horizon)
future_open = future_close * (1 + pct_change * 0.5)
future_high = future_close * (1 + abs(pct_change))
future_low = future_close * (1 - abs(pct_change))
future_volume = np.linspace(btc['Volume'].iloc[-60:].mean(), btc['Volume'].iloc[-60:].mean() * 1.2, forecast_horizon)

future_open   = np.array(future_open).ravel()
future_high   = np.array(future_high).ravel()
future_low    = np.array(future_low).ravel()
future_close  = np.array(future_close).ravel()
future_volume = np.array(future_volume).ravel()
future_df = pd.DataFrame({
    'Date': future_dates,
    'Open': future_open,
    'High': future_high,
    'Low': future_low,
    'Close': future_close,
    'Volume': future_volume
})

future_df.to_csv(f"bitcoin_future_30days_{model_type}.csv", index=False)
plot_future_forecast(future_df, model_type)
'''

# main.py
from data_pipeline import load_local_bitcoin_data, preprocess_data
from model import build_model, train_model
from evaluation import evaluate_model
from visualize import plot_training, plot_predictions, plot_future_forecast
import numpy as np
import pandas as pd
import os

# --- 1. Load local data ---
btc = load_local_bitcoin_data("btc.csv")
print(f"✅ Dataset loaded: {btc.shape[0]} rows")

# --- 2. Preprocess data ---
look_back = 60
forecast_horizon = 30
X_train, X_test, y_train, y_test, scaler = preprocess_data(btc, look_back, forecast_horizon)

# --- 3. Build model ---
model_type = "LSTM"  # Chọn mô hình: "LSTM", "GRU", "RNN", hoặc "CNN_LSTM"
model = build_model(model_type=model_type, look_back=look_back, forecast_horizon=forecast_horizon)
history = train_model(model, X_train, y_train)

# --- 4. Predict ---
pred_test_scaled = model.predict(X_test)
pred_test = scaler.inverse_transform(pred_test_scaled.reshape(-1, 1)).reshape(pred_test_scaled.shape)
y_test_true = scaler.inverse_transform(y_test.reshape(-1, 1)).reshape(y_test.shape)

# --- 5. Evaluate ---
y_true_eval = y_test_true.reshape(y_test_true.shape[0], -1)
pred_eval = pred_test.reshape(pred_test.shape[0], -1)
metrics = evaluate_model(y_true_eval, pred_eval)

# --- 6. Visualize Training & Prediction ---
plot_training(history, model_type)
plot_predictions(y_test_true, pred_test, btc.index, model_type)

# --- 7. Future Forecast ---
last_60 = scaler.transform(btc[['Close']])[-look_back:]
last_60 = np.expand_dims(last_60, axis=0)
future_scaled = model.predict(last_60)
future_close = scaler.inverse_transform(future_scaled).flatten()

future_dates = pd.date_range(start=btc.index[-1] + pd.Timedelta(days=1), periods=forecast_horizon)
pct_change = np.random.normal(loc=0, scale=0.01, size=forecast_horizon)
future_open = future_close * (1 + pct_change * 0.5)
future_high = future_close * (1 + abs(pct_change))
future_low = future_close * (1 - abs(pct_change))
future_volume = np.linspace(
    btc['Volume'].iloc[-60:].mean(),
    btc['Volume'].iloc[-60:].mean() * 1.2,
    forecast_horizon
)

# Ép toàn bộ về 1D
future_open   = np.array(future_open).ravel()
future_high   = np.array(future_high).ravel()
future_low    = np.array(future_low).ravel()
future_close  = np.array(future_close).ravel()
future_volume = np.array(future_volume).ravel()

future_df = pd.DataFrame({
    'Date': future_dates,
    'Open': future_open,
    'High': future_high,
    'Low': future_low,
    'Close': future_close,
    'Volume': future_volume
})

# --- 8. Save CSV & Plot Forecast ---
save_dir = os.path.join("results", model_type)
os.makedirs(save_dir, exist_ok=True)
csv_path = os.path.join(save_dir, f"bitcoin_future_30days_{model_type}.csv")
future_df.to_csv(csv_path, index=False)
print(f"✅ Saved forecast data to {csv_path}")

plot_future_forecast(future_df, model_type)

# --- 9. Summary ---
print("\n📊 30-DAY FORECAST SUMMARY")
print(f"First Day: ${future_close[0]:,.2f}")
print(f"Last Day:  ${future_close[-1]:,.2f}")
print(f"Change:    ${future_close[-1] - future_close[0]:,.2f} ({(future_close[-1]/future_close[0]-1)*100:.2f}%)")
print(f"Average:   ${np.mean(future_close):,.2f}")
print(f"Volatility: ${np.std(future_close):,.2f}")
print(f"Trend: {'BULLISH 📈' if future_close[-1] > future_close[0] else 'BEARISH 📉'}")
'''