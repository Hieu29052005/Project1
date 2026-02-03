# model_train.py

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, SimpleRNN, Dense, Dropout, Conv1D, MaxPooling1D
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

def get_callbacks():
    early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-5, verbose=1)
    return [early_stop, reduce_lr]

def build_model(model_type="LSTM", look_back=60, forecast_horizon=30):
    model = Sequential()
    if model_type == "LSTM":
        model.add(LSTM(64, return_sequences=True, input_shape=(look_back, 1), dropout=0.2, recurrent_dropout=0.2))
        model.add(LSTM(64, return_sequences=False, dropout=0.2, recurrent_dropout=0.2))
    elif model_type == "GRU":
        model.add(GRU(64, return_sequences=True, input_shape=(look_back, 1), dropout=0.3))
        model.add(GRU(32, return_sequences=False, dropout=0.3))
    elif model_type == "RNN":
        model.add(SimpleRNN(64, return_sequences=True, input_shape=(look_back, 1)))
        model.add(SimpleRNN(64, return_sequences=False))
    elif model_type == "CNN_LSTM":
        model.add(Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=(look_back, 1)))
        model.add(MaxPooling1D(pool_size=2))
        model.add(Dropout(0.25))
        model.add(LSTM(64, return_sequences=True))
        model.add(LSTM(64, return_sequences=False))
    else:
        raise ValueError("Invalid model type. Choose LSTM, GRU, RNN, or CNN_LSTM.")

    model.add(Dense(32, activation='relu'))
    model.add(Dropout(0.2))
    model.add(Dense(forecast_horizon))

    model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
    return model

def train_model(model, X_train, y_train):
    history = model.fit(
        X_train, y_train,
        epochs=15,
        batch_size=32,
        validation_split=0.1,
        callbacks=get_callbacks(),
        verbose=1
    )
    return history
'''

# model_train.py (Advanced Version)
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    LSTM, GRU, SimpleRNN, Dense, Dropout,
    Conv1D, MaxPooling1D, BatchNormalization, Bidirectional
)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.optimizers import AdamW


# -----------------------------
# ⚙️ Callback cấu hình
# -----------------------------
def get_callbacks():
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=7,
        restore_best_weights=True,
        verbose=1
    )
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=4,
        min_lr=1e-5,
        verbose=1
    )
    return [early_stop, reduce_lr]

# -----------------------------
# 🧠 Hàm xây dựng mô hình
# -----------------------------
def build_model(model_type="LSTM", look_back=60, forecast_horizon=30):
    model = Sequential()

    if model_type == "LSTM":
        # Multi-layer BiLSTM model
        model.add(Bidirectional(LSTM(128, return_sequences=True, input_shape=(look_back, 1))))
        model.add(BatchNormalization())
        model.add(Dropout(0.3))
        model.add(Bidirectional(LSTM(64, return_sequences=True)))
        model.add(BatchNormalization())
        model.add(Dropout(0.3))
        model.add(LSTM(32, return_sequences=False))
        model.add(Dense(64, activation='relu'))
        model.add(Dropout(0.2))
        model.add(Dense(forecast_horizon))

    elif model_type == "GRU":
        # Multi-layer GRU model
        model.add(GRU(128, return_sequences=True, input_shape=(look_back, 1)))
        model.add(BatchNormalization())
        model.add(Dropout(0.3))
        model.add(GRU(64, return_sequences=True))
        model.add(BatchNormalization())
        model.add(Dropout(0.3))
        model.add(GRU(32, return_sequences=False))
        model.add(Dense(64, activation='relu'))
        model.add(Dropout(0.3))
        model.add(Dense(forecast_horizon))

    elif model_type == "RNN":
        # Deep RNN stack
        model.add(SimpleRNN(128, return_sequences=True, input_shape=(look_back, 1)))
        model.add(Dropout(0.3))
        model.add(SimpleRNN(64, return_sequences=True))
        model.add(Dropout(0.3))
        model.add(SimpleRNN(32, return_sequences=False))
        model.add(Dense(64, activation='relu'))
        model.add(Dropout(0.3))
        model.add(Dense(forecast_horizon))

    elif model_type == "CNN_LSTM":
        # Hybrid CNN-LSTM (Feature extraction + sequence modeling)
        model.add(Conv1D(filters=128, kernel_size=3, activation='relu', padding='causal', input_shape=(look_back, 1)))
        model.add(BatchNormalization())
        model.add(Conv1D(filters=64, kernel_size=3, activation='relu', padding='causal'))
        model.add(MaxPooling1D(pool_size=2))
        model.add(Dropout(0.3))
        model.add(LSTM(128, return_sequences=True))
        model.add(LSTM(64, return_sequences=False))
        model.add(Dense(64, activation='relu'))
        model.add(Dropout(0.3))
        model.add(Dense(forecast_horizon))

    else:
        raise ValueError("Invalid model type. Choose LSTM, GRU, RNN, or CNN_LSTM.")

    optimizer = Adam(learning_rate=0.001)
    model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
    model.summary()
    return model

# -----------------------------
# 🚀 Hàm huấn luyện
# -----------------------------
def train_model(model, X_train, y_train):
    history = model.fit(
        X_train, y_train,
        epochs=20,
        batch_size=32,
        validation_split=0.1,
        callbacks=get_callbacks(),
        verbose=1
    )
    return history
'''