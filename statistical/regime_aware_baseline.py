import numpy as np
import pandas as pd
from scipy import interpolate
from scipy.optimize import minimize_scalar
import warnings
warnings.filterwarnings('ignore')

def seed_everything(seed=42):
    np.random.seed(seed)

seed_everything()

# Load data
train_df = pd.read_parquet("/kaggle/input/nk-iv-prediction/train_data.parquet")
test_df = pd.read_parquet("/kaggle/input/nk-iv-prediction/test_data.parquet") 
submission_df = pd.read_csv("/kaggle/input/nk-iv-prediction/sample_submission.csv")

print(f"Train shape: {train_df.shape}")
print(f"Test shape: {test_df.shape}")
print(f"Submission shape: {submission_df.shape}")

# STEP 1: AGGRESSIVE OUTLIER REMOVAL BASED ON HINTS
print("\n=== STEP 1: AGGRESSIVE OUTLIER CLEANING ===")

# Get all IV columns
iv_cols = [col for col in train_df.columns if '_iv_' in col]
print(f"Found {len(iv_cols)} IV columns in training data")

# Clean outliers more aggressively based on hints
# Remove clearly unrealistic values (>1000, negative, etc.)
cleaned_train = train_df.copy()

for col in iv_cols:
    original_count = cleaned_train[col].notna().sum()
    
    # Remove extreme outliers mentioned in hints
    cleaned_train.loc[cleaned_train[col] > 10, col] = np.nan  # Much more aggressive than 1000
    cleaned_train.loc[cleaned_train[col] < 0, col] = np.nan   # Remove negative IVs
    
    # Also remove values that are statistically impossible (beyond 99.9th percentile)
    if cleaned_train[col].notna().any():
        q999 = cleaned_train[col].quantile(0.985)
        q001 = cleaned_train[col].quantile(0.001)
        cleaned_train.loc[cleaned_train[col] > q999, col] = np.nan
        cleaned_train.loc[cleaned_train[col] < q001, col] = np.nan
    
    cleaned_count = cleaned_train[col].notna().sum()
    removed_count = original_count - cleaned_count
    
    if removed_count > 0:
        print(f"{col}: removed {removed_count} outliers ({removed_count/original_count*100:.1f}%)")

# STEP 2: IDENTIFY THE STRUCTURAL PATTERN
print("\n=== STEP 2: STRUCTURAL ANALYSIS ===")

# Extract strikes from column names
def extract_strike(col_name):
    """Extract strike price from column name like 'call_iv_24000'"""
    if '_iv_' in col_name:
        return float(col_name.split('_iv_')[1])
    return None

# Separate calls and puts with their strikes
call_cols = [col for col in iv_cols if col.startswith('call_iv_')]
put_cols = [col for col in iv_cols if col.startswith('put_iv_')]

call_strikes = sorted([extract_strike(col) for col in call_cols])
put_strikes = sorted([extract_strike(col) for col in put_cols])

print(f"Call strikes range: {min(call_strikes)} to {max(call_strikes)}")
print(f"Put strikes range: {min(put_strikes)} to {max(put_strikes)}")

# Check what strikes are missing in test but present in submission
test_iv_cols = [col for col in test_df.columns if '_iv_' in col]
submission_iv_cols = [col for col in submission_df.columns if '_iv_' in col]

missing_in_train = set(test_iv_cols) - set(iv_cols)
print(f"Strikes in test but not in train: {sorted(missing_in_train)}")

# STEP 3: IMPLEMENT VOLATILITY SURFACE INTERPOLATION/EXTRAPOLATION
print("\n=== STEP 3: VOLATILITY SURFACE MODELING ===")

def fit_volatility_smile(underlying_price, strikes, ivs, option_type='call'):
    """
    Fit a volatility smile using polynomial interpolation with extrapolation
    This is much simpler and faster than ML models
    """
    # Remove NaN values
    valid_mask = ~np.isnan(ivs)
    valid_strikes = np.array(strikes)[valid_mask]
    valid_ivs = np.array(ivs)[valid_mask]
    
    if len(valid_strikes) < 2:
        return None
    
    # Use log-moneyness as the x variable (this is standard in volatility modeling)
    log_moneyness = np.log(valid_strikes / underlying_price)
    
    # Fit a polynomial (degree 2 is often sufficient for volatility smiles)
    # Higher degrees can cause overfitting
    try:
        poly_coeffs = np.polyfit(log_moneyness, valid_ivs, deg=min(2, len(valid_strikes)-1))
        return np.poly1d(poly_coeffs)
    except:
        return None

def predict_iv_for_row(row, target_strikes, option_type='call'):
    """Predict IV for a single row using volatility smile interpolation"""
    underlying = row['underlying']
    
    # Get existing IV values for this option type
    if option_type == 'call':
        relevant_cols = [col for col in call_cols if col in row.index]
    else:
        relevant_cols = [col for col in put_cols if col in row.index]
    
    # Extract strikes and IV values
    strikes = [extract_strike(col) for col in relevant_cols]
    ivs = [row[col] for col in relevant_cols]
    
    # Fit the volatility smile
    smile_func = fit_volatility_smile(underlying, strikes, ivs, option_type)
    
    if smile_func is None:
        # Fallback to median of available IVs
        valid_ivs = [iv for iv in ivs if not np.isnan(iv)]
        return np.median(valid_ivs) if valid_ivs else 0.235
    
    # Predict for target strikes
    predictions = {}
    for strike in target_strikes:
        log_moneyness = np.log(strike / underlying)
        pred_iv = smile_func(log_moneyness)
        
        # Ensure reasonable bounds
        pred_iv = np.clip(pred_iv, 0.19, 0.6)
        predictions[strike] = pred_iv
    
    return predictions

# STEP 4: SIMPLE STATISTICAL APPROACH (BASED ON HINTS)
print("\n=== STEP 4: STATISTICAL MODELING ===")

# For each missing IV in test, use a simple statistical relationship
# The hint suggests this works better than complex ML

def simple_statistical_prediction(test_row, train_data):
    """
    Simple statistical approach: for each missing IV, find similar market conditions
    in training data and use median/weighted average
    """
    underlying = test_row['underlying']
    
    # Find training rows with similar underlying price (within 1% range)
    price_tolerance = 0.01
    similar_mask = np.abs(train_data['underlying'] - underlying) / underlying < price_tolerance
    
    if similar_mask.sum() == 0:
        # Expand tolerance if no similar prices found
        price_tolerance = 0.05
        similar_mask = np.abs(train_data['underlying'] - underlying) / underlying < price_tolerance
    
    similar_rows = train_data[similar_mask]
    
    if len(similar_rows) == 0:
        return {}
    
    # For each IV column, take the median of similar rows
    predictions = {}
    for col in iv_cols:
        if col in similar_rows.columns:
            valid_ivs = similar_rows[col].dropna()
            if len(valid_ivs) > 0:
                predictions[col] = valid_ivs.median()
    
    return predictions

# STEP 5: HYBRID APPROACH - COMBINE BOTH METHODS
print("\n=== STEP 5: GENERATING PREDICTIONS ===")

# Create a copy of test data to fill
filled_test = test_df.copy()

# Track prediction methods used
method_counts = {'statistical': 0, 'smile_interpolation': 0, 'fallback': 0}

for idx, row in test_df.iterrows():
    if idx % 1000 == 0:
        print(f"Processing row {idx}/{len(test_df)}")
    
    # Method 1: Simple statistical approach
    stat_preds = simple_statistical_prediction(row, cleaned_train)
    
    # Method 2: Volatility smile interpolation for missing strikes
    # Get strikes that need prediction
    missing_call_strikes = []
    missing_put_strikes = []
    
    for col in test_iv_cols:
        if pd.isna(row[col]):
            strike = extract_strike(col)
            if col.startswith('call_'):
                missing_call_strikes.append(strike)
            else:
                missing_put_strikes.append(strike)
    
    # Predict missing calls
    if missing_call_strikes:
        call_preds = predict_iv_for_row(row, missing_call_strikes, 'call')
        if isinstance(call_preds, dict):
            for strike, pred_iv in call_preds.items():
                col_name = f'call_iv_{int(strike)}'
                if col_name in filled_test.columns:
                    filled_test.loc[idx, col_name] = pred_iv
                    method_counts['smile_interpolation'] += 1
    
    # Predict missing puts
    if missing_put_strikes:
        put_preds = predict_iv_for_row(row, missing_put_strikes, 'put')
        if isinstance(put_preds, dict):
            for strike, pred_iv in put_preds.items():
                col_name = f'put_iv_{int(strike)}'
                if col_name in filled_test.columns:
                    filled_test.loc[idx, col_name] = pred_iv
                    method_counts['smile_interpolation'] += 1
    
    # Fill any remaining NaNs with statistical predictions
    for col in test_iv_cols:
        if pd.isna(filled_test.loc[idx, col]) and col in stat_preds:
            filled_test.loc[idx, col] = stat_preds[col]
            method_counts['statistical'] += 1

print(f"Method usage: {method_counts}")

# STEP 6: FINAL FALLBACK AND VALIDATION
print("\n=== STEP 6: FINAL VALIDATION ===")

# Check for any remaining NaNs
remaining_nans = filled_test[test_iv_cols].isna().sum().sum()
print(f"Remaining NaNs: {remaining_nans}")

if remaining_nans > 0:
    # Use sample submission values as ultimate fallback (hint suggests this is good!)
    for col in test_iv_cols:
        if col in submission_df.columns:
            nan_mask = filled_test[col].isna()
            if nan_mask.any():
                filled_test.loc[nan_mask, col] = submission_df.loc[nan_mask, col]
                method_counts['fallback'] += nan_mask.sum()

# Create final submission
final_submission = filled_test[submission_df.columns].copy()

# Ensure no NaNs remain
assert not final_submission.isna().any().any(), "Submission still contains NaN values!"

# Save submission
final_submission.to_csv("simple_statistical_submission.csv", index=False)
print(f"Submission saved with shape: {final_submission.shape}")