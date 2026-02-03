# data_pipeline.py
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def load_bitcoin_data(start="2023-01-01", end="2026-01-01"):
    btc = yf.download("BTC-USD", start=start, end=end)
    btc = btc[['Open', 'High', 'Low', 'Close', 'Volume']]
    btc.dropna(inplace=True)
    return btc

def preprocess_data(btc, look_back=60, forecast_horizon=30):
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_close = scaler.fit_transform(btc[['Close']])

    def create_dataset(data, look_back=60, forecast_horizon=30):
        X, y = [], []
        for i in range(len(data) - look_back - forecast_horizon):
            X.append(data[i:i + look_back])
            y.append(data[i + look_back:i + look_back + forecast_horizon])
        return np.array(X), np.array(y)

    X, y = create_dataset(scaled_close, look_back, forecast_horizon)
    split = int(len(X) * 0.9)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    return X_train, X_test, y_train, y_test, scaler
'''

# data_pipeline.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def load_local_bitcoin_data(file_path):
    """
    Load dữ liệu Bitcoin từ file CSV local.
    File phải có các cột: ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
    """
    btc = pd.read_csv(file_path)
    if 'Date' in btc.columns:
        btc['Date'] = pd.to_datetime(btc['Date'])
        btc.set_index('Date', inplace=True)
    btc = btc[['Open', 'High', 'Low', 'Close', 'Volume']]
    btc.dropna(inplace=True)
    return btc

def preprocess_data(btc, look_back=60, forecast_horizon=30):
    """
    Chuẩn hóa dữ liệu và chia thành X_train, X_test, y_train, y_test
    """
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_close = scaler.fit_transform(btc[['Close']])

    def create_dataset(data, look_back, forecast_horizon):
        X, y = [], []
        for i in range(len(data) - look_back - forecast_horizon):
            X.append(data[i:i + look_back])
            y.append(data[i + look_back:i + look_back + forecast_horizon])
        return np.array(X), np.array(y)

    X, y = create_dataset(scaled_close, look_back, forecast_horizon)
    split = int(len(X) * 0.9)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    return X_train, X_test, y_train, y_test, scaler
'''