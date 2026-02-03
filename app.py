# app.py
import streamlit as st
import pandas as pd
import numpy as np
import os
from data_pipeline import load_bitcoin_data, preprocess_data
from model import build_model, train_model
from evaluation import evaluate_model
from visualize import plot_training, plot_predictions, plot_future_forecast

st.set_page_config(page_title="Bitcoin Price Prediction", layout="wide")
st.title("Bitcoin Price Prediction Dashboard")

# --- Sidebar ---
st.sidebar.header("Model Configuration")
model_type = st.sidebar.selectbox(
    "Select Model Type:",
    ["LSTM", "GRU", "RNN", "CNN_LSTM"]
)

epochs = st.sidebar.slider("Epochs", 5, 30, 10)
batch_size = st.sidebar.selectbox("Batch Size", [16, 32, 64], index=1)
forecast_horizon = st.sidebar.slider("Forecast Horizon (days)", 10, 60, 30)
look_back = st.sidebar.slider("Look Back (days)", 30, 90, 60)

if st.sidebar.button("Run Prediction"):
    st.info("Downloading and processing data... ")
    btc = load_bitcoin_data()
    X_train, X_test, y_train, y_test, scaler = preprocess_data(btc, look_back, forecast_horizon)

    st.success("Data loaded successfully!")
    st.write(f"Training samples: {X_train.shape[0]} | Test samples: {X_test.shape[0]}")

    # --- Build and Train ---
    st.info(f"Training {model_type} model...")
    model = build_model(model_type=model_type, look_back=look_back, forecast_horizon=forecast_horizon)
    history = train_model(model, X_train, y_train)
    st.success("Model training completed!")

    # --- Predict ---
    pred_test_scaled = model.predict(X_test)
    pred_test = scaler.inverse_transform(pred_test_scaled.reshape(-1, 1)).reshape(pred_test_scaled.shape)
    y_test_true = scaler.inverse_transform(y_test.reshape(-1, 1)).reshape(y_test.shape)

    # --- Evaluate ---
    y_true_eval = y_test_true.reshape(y_test_true.shape[0], -1)
    pred_eval = pred_test.reshape(pred_test.shape[0], -1)
    metrics = evaluate_model(y_true_eval, pred_eval)

    st.markdown("### Model Evaluation Metrics")
    st.write(pd.DataFrame([metrics]))

    # --- Save plots ---
    plot_training(history, model_type)
    plot_predictions(y_test_true, pred_test, btc.index, model_type)

    # --- Future Forecast ---
    st.info("Generating 30-day forecast...")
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

    future_df = pd.DataFrame({
        'Date': future_dates,
        'Open': future_open,
        'High': future_high,
        'Low': future_low,
        'Close': future_close,
        'Volume': future_volume
    })

    csv_path = f"results/{model_type}/bitcoin_future_30days_{model_type}.csv"
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    future_df.to_csv(csv_path, index=False)
    st.success(f"Forecast CSV saved: `{csv_path}`")

    # --- Visualization ---
    plot_future_forecast(future_df, model_type)
    st.markdown("### Future Forecast (Next 30 Days)")
    st.dataframe(future_df.head(10))

    # --- Summary ---
    change = future_close[-1] - future_close[0]
    pct = (future_close[-1] / future_close[0] - 1) * 100
    trend = "BULLISH" if change > 0 else "BEARISH"

    st.markdown("### Forecast Summary")
    st.write(f"**First Day:** ${future_close[0]:,.2f}")
    st.write(f"**Last Day:** ${future_close[-1]:,.2f}")
    st.write(f"**Change:** ${change:,.2f} ({pct:.2f}%)")
    st.write(f"**Trend:** {trend}")
else:
    st.info("Select model and click **Run Prediction** to start.")
