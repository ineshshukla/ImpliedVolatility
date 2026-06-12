import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error

def evaluate_submission_csv(csv_path, test_df_path, sample_submission_path):
    """Evaluate a submission CSV against sample_submission.csv using NaN mask from test_df"""
    # Load files
    predicted = pd.read_csv(csv_path)
    test_df = pd.read_parquet(test_df_path)
    sample = pd.read_csv(sample_submission_path)

    # Sanity checks
    assert predicted.shape == sample.shape, "Shape mismatch with sample submission"
    iv_cols = [col for col in sample.columns if "_iv_" in col]
    
    nan_mask = test_df[iv_cols].isna()
    y_true = sample[iv_cols][nan_mask]
    y_pred = predicted[iv_cols][nan_mask]

    # Flatten and filter valid
    y_true_flat = y_true.values.ravel()
    y_pred_flat = y_pred.values.ravel()
    valid = ~np.isnan(y_true_flat) & ~np.isnan(y_pred_flat)

    mse = mean_squared_error(y_true_flat[valid], y_pred_flat[valid])
    rmse = np.sqrt(mse)

    print(f"✅ RMSE on predicted submission: {rmse:.6f}")
    return rmse

evaluate_submission_csv(
    csv_path="./volatility_surface_submission.csv",
    test_df_path="./test_data.parquet",
    sample_submission_path="./sample_submission.csv"
)
