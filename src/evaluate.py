import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluate(y_true, y_pred, name="Model"):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    r2 = r2_score(y_true, y_pred)
    print(f"{name:20s} MAE={mae:.5f}  RMSE={rmse:.5f}  R2={r2:.4f}")
    return mae, rmse, r2


def compare_models(results_dict):
    """results_dict: {'Model Name': (mae, rmse, r2), ...}"""
    return pd.DataFrame(results_dict, index=['MAE', 'RMSE', 'R2'])