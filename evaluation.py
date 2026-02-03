# evaluation.py
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
import math

def evaluate_model(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-10))) * 100

    status = "GOOD ✅" if r2 > 0.7 else "AVERAGE ⚠️" if r2 > 0.2 else "POOR ❌"

    print("\n📉 MODEL PERFORMANCE")
    print(f"MAE:   ${mae:,.2f}")
    print(f"RMSE:  ${rmse:,.2f}")
    print(f"R²:    {r2:.4f}")
    print(f"MAPE:  {mape:.2f}%")
    print(f"Status: {status}")

    return {"MAE": mae, "RMSE": rmse, "R2": r2, "MAPE": mape, "Status": status}
