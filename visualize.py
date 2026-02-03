# visualize.py
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import numpy as np
import os

def ensure_result_dir(model_name):
    folder = os.path.join("results", model_name)
    os.makedirs(folder, exist_ok=True)
    return folder

def plot_training(history, model_name="Model"):
    save_dir = ensure_result_dir(model_name)
    sns.set_style("whitegrid")
    plt.figure(figsize=(14,5))

    # Loss
    plt.subplot(1,2,1)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title(f"{model_name} - Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss (MSE)")
    plt.legend()

    # MAE
    plt.subplot(1,2,2)
    plt.plot(history.history['mae'], label='Training MAE')
    plt.plot(history.history['val_mae'], label='Validation MAE')
    plt.title(f"{model_name} - Training MAE")
    plt.xlabel("Epoch")
    plt.ylabel("MAE")
    plt.legend()

    plt.tight_layout()
    save_path = os.path.join(save_dir, f"{model_name}_training_history.png")
    plt.savefig(save_path, dpi=300)
    print(f"✅ Saved training history to {save_path}")
    plt.close()

def plot_predictions(y_test_true, pred_test, btc_index, model_name="Model"):
    save_dir = ensure_result_dir(model_name)
    y_test_mean = y_test_true.mean(axis=1)
    pred_mean = pred_test.mean(axis=1)
    y_min, y_max = y_test_true.min(axis=1), y_test_true.max(axis=1)
    pred_min, pred_max = pred_test.min(axis=1), pred_test.max(axis=1)

    y_min, y_max, pred_min, pred_max, y_test_mean, pred_mean = [
        np.array(a).ravel() for a in [y_min, y_max, pred_min, pred_max, y_test_mean, pred_mean]
    ]

    plt.figure(figsize=(14,6))
    plt.plot(btc_index[-len(y_test_mean):], y_test_mean, label='Actual Mean', color='blue')
    plt.fill_between(btc_index[-len(y_test_mean):], y_min, y_max, color='blue', alpha=0.2, label='Actual Range')
    plt.plot(btc_index[-len(pred_mean):], pred_mean, label=f'Predicted Mean ({model_name})', color='orange')
    plt.fill_between(btc_index[-len(pred_mean):], pred_min, pred_max, color='orange', alpha=0.2, label='Predicted Range')

    plt.title(f"{model_name} - Bitcoin Multi-step Forecast (Min–Max Range)")
    plt.xlabel("Date")
    plt.ylabel("Price (USD)")
    plt.legend()
    plt.tight_layout()

    save_path = os.path.join(save_dir, f"{model_name}_predictions.png")
    plt.savefig(save_path, dpi=300)
    print(f"✅ Saved prediction plot to {save_path}")
    plt.close()

def plot_future_forecast(future_df, model_name="Model"):
    save_dir = ensure_result_dir(model_name)

    # --- Line chart ---
    plt.figure(figsize=(12,6))
    plt.plot(future_df['Date'], future_df['Close'], marker='o', color='orange', label='Predicted Close')
    plt.title(f"📈 Predicted Bitcoin Close Price (Next 30 Days - {model_name})")
    plt.xlabel("Date")
    plt.ylabel("Price (USD)")
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    plt.tight_layout()

    save_path_line = os.path.join(save_dir, f"{model_name}_future_line.png")
    plt.savefig(save_path_line, dpi=300)
    print(f"✅ Saved future line chart to {save_path_line}")
    plt.close()

    # --- Candlestick chart ---
    fig = go.Figure(data=[go.Candlestick(
        x=future_df['Date'],
        open=future_df['Open'],
        high=future_df['High'],
        low=future_df['Low'],
        close=future_df['Close'],
        increasing_line_color='green',
        decreasing_line_color='red'
    )])
    fig.update_layout(
        title=f"🕯️ Bitcoin 30-Day Price Forecast ({model_name})",
        xaxis_title="Date", yaxis_title="Price (USD)",
        template="plotly_white", xaxis_rangeslider_visible=False
    )

    save_path_html = os.path.join(save_dir, f"{model_name}_future_candlestick.html")
    fig.write_html(save_path_html)
    print(f"✅ Saved candlestick chart to {save_path_html}")
