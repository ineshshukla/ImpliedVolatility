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
    Enhanced volatility smile fitting with multiple mathematical approaches
    """
    # Remove NaN values
    valid_mask = ~np.isnan(ivs)
    valid_strikes = np.array(strikes)[valid_mask]
    valid_ivs = np.array(ivs)[valid_mask]
    
    if len(valid_strikes) < 2:
        return None
    
    # Use log-moneyness as the x variable (standard in volatility modeling)
    log_moneyness = np.log(valid_strikes / underlying_price)
    
    # MATHEMATICAL ENHANCEMENT: Try multiple fitting approaches and choose best
    best_fit = None
    best_score = float('inf')
    
    # METHOD 1: Quadratic fit (standard for volatility smile)
    if len(valid_strikes) >= 3:
        try:
            coeffs = np.polyfit(log_moneyness, valid_ivs, deg=2)
            # Ensure convex smile (positive curvature)
            if coeffs[0] < 0:
                coeffs[0] = abs(coeffs[0]) * 0.1  # Small positive curvature
            
            poly_func = np.poly1d(coeffs)
            # Calculate fit quality
            pred_ivs = poly_func(log_moneyness)
            mse = np.mean((pred_ivs - valid_ivs) ** 2)
            
            if mse < best_score:
                best_score = mse
                best_fit = poly_func
        except:
            pass
    
    # METHOD 2: Cubic fit for more flexibility (if enough points)
    if len(valid_strikes) >= 4:
        try:
            coeffs = np.polyfit(log_moneyness, valid_ivs, deg=3)
            poly_func = np.poly1d(coeffs)
            pred_ivs = poly_func(log_moneyness)
            mse = np.mean((pred_ivs - valid_ivs) ** 2)
            
            # Only use if significantly better and reasonable extrapolation
            if mse < best_score * 0.8:  # 20% improvement threshold
                best_score = mse
                best_fit = poly_func
        except:
            pass
    
    # METHOD 3: Linear fit (fallback)
    if best_fit is None:
        try:
            coeffs = np.polyfit(log_moneyness, valid_ivs, deg=1)
            best_fit = np.poly1d(coeffs)
        except:
            return None
    
    return best_fit

def predict_iv_for_row(row, target_strikes, option_type='call'):
    """Enhanced IV prediction with multiple mathematical constraints"""
    underlying = row['underlying']
    
    # Get existing IV values for this option type
    if option_type == 'call':
        relevant_cols = [col for col in call_cols if col in row.index]
    else:
        relevant_cols = [col for col in put_cols if col in row.index]
    
    # Extract strikes and IV values
    strikes = [extract_strike(col) for col in relevant_cols]
    ivs = [row[col] for col in relevant_cols]
    
    # ENHANCEMENT: Remove outlier IVs before fitting
    valid_pairs = [(s, iv) for s, iv in zip(strikes, ivs) if not np.isnan(iv)]
    if len(valid_pairs) >= 2:
        strikes_clean, ivs_clean = zip(*valid_pairs)
        
        # Remove IV outliers using IQR method
        if len(ivs_clean) >= 4:
            q25, q75 = np.percentile(ivs_clean, [25, 75])
            iqr = q75 - q25
            lower_bound = q25 - 1.5 * iqr
            upper_bound = q75 + 1.5 * iqr
            
            valid_pairs = [(s, iv) for s, iv in valid_pairs 
                          if lower_bound <= iv <= upper_bound]
            strikes, ivs = zip(*valid_pairs) if valid_pairs else ([], [])
        else:
            strikes, ivs = strikes_clean, ivs_clean
    
    # Fit the enhanced volatility smile
    smile_func = fit_volatility_smile(underlying, strikes, ivs, option_type)
    
    if smile_func is None:
        # ENHANCED FALLBACK: Use quantile-based estimate
        valid_ivs = [iv for iv in ivs if not np.isnan(iv)]
        if valid_ivs:
            # Use robust statistics
            q25, q50, q75 = np.percentile(valid_ivs, [25, 50, 75])
            base_iv = 0.1 * q25 + 0.8 * q50 + 0.1 * q75  # Robust central tendency
        else:
            base_iv = 0.18  # Conservative default
        
        return {strike: base_iv for strike in target_strikes}
    
    # Predict for target strikes with enhanced mathematical constraints
    predictions = {}
    for strike in target_strikes:
        log_moneyness = np.log(strike / underlying)
        pred_iv = smile_func(log_moneyness)
        
        # MATHEMATICAL BOUNDS: Dynamic bounds based on existing data
        if ivs:
            data_min = min([iv for iv in ivs if not np.isnan(iv)])
            data_max = max([iv for iv in ivs if not np.isnan(iv)])
            data_range = data_max - data_min
            
            # Allow extrapolation but within reasonable bounds
            dynamic_lower = max(0.05, data_min - 0.5 * data_range)
            dynamic_upper = min(3.0, data_max + 0.5 * data_range)
        else:
            dynamic_lower, dynamic_upper = 0.08, 2.0
        
        # Apply moneyness-specific bounds
        moneyness = underlying / strike
        if moneyness > 1.3:  # Very deep ITM
            dynamic_upper = min(dynamic_upper, 1.5)
        elif moneyness < 0.7:  # Very deep OTM
            dynamic_lower = max(dynamic_lower, 0.1)
            dynamic_upper = min(dynamic_upper, 3.5)
        
        pred_iv = np.clip(pred_iv, dynamic_lower, dynamic_upper)
        predictions[strike] = pred_iv
    
    return predictions

# STEP 4: ENHANCED STATISTICAL APPROACH WITH MULTIPLE MATHEMATICAL METHODS
print("\n=== STEP 4: ENHANCED MULTI-METHOD STATISTICAL MODELING ===")

def enhanced_statistical_prediction(test_row, train_data):
    """
    Enhanced statistical approach with multiple mathematical methods and ensemble
    """
    underlying = test_row['underlying']
    
    # METHOD 1: Multi-tolerance exponential weighting
    tolerances = [0.002, 0.005, 0.01, 0.02, 0.04]  # Very tight to loose
    predictions_ensemble = {}
    
    for tolerance in tolerances:
        similar_mask = np.abs(train_data['underlying'] - underlying) / underlying < tolerance
        if similar_mask.sum() >= 3:  # Need minimum samples
            similar_rows = train_data[similar_mask]
            
            # Exponential distance weighting
            distances = np.abs(similar_rows['underlying'] - underlying) / underlying
            weights = np.exp(-distances * 200)  # Very sharp exponential decay
            weights = weights / weights.sum()
            
            # Weighted predictions for each IV
            for col in iv_cols:
                if col in similar_rows.columns:
                    valid_ivs = similar_rows[col].dropna()
                    if len(valid_ivs) > 0:
                        if col not in predictions_ensemble:
                            predictions_ensemble[col] = []
                        
                        # Get corresponding weights for valid IVs
                        valid_weights = weights[similar_rows[col].notna()]
                        valid_weights = valid_weights / valid_weights.sum()
                        
                        weighted_pred = np.average(valid_ivs, weights=valid_weights)
                        predictions_ensemble[col].append(weighted_pred)
            
            break  # Use tightest tolerance that gives enough samples
    
    # METHOD 2: Quantile-based predictions (robust to outliers)
    for tolerance in [0.01, 0.03]:
        similar_mask = np.abs(train_data['underlying'] - underlying) / underlying < tolerance
        if similar_mask.sum() >= 5:
            similar_rows = train_data[similar_mask]
            
            for col in iv_cols:
                if col in similar_rows.columns:
                    valid_ivs = similar_rows[col].dropna()
                    if len(valid_ivs) >= 3:
                        if col not in predictions_ensemble:
                            predictions_ensemble[col] = []
                        
                        # Use multiple quantiles for robustness
                        q25 = np.percentile(valid_ivs, 25)
                        q50 = np.percentile(valid_ivs, 50)  # Median
                        q75 = np.percentile(valid_ivs, 75)
                        
                        # Weighted combination of quantiles
                        robust_pred = 0.2 * q25 + 0.6 * q50 + 0.2 * q75
                        predictions_ensemble[col].append(robust_pred)
            break
    
    # METHOD 3: Nearest neighbor with strike-specific adjustment
    for col in iv_cols:
        if col in train_data.columns:
            strike = extract_strike(col)
            if strike:
                # Find samples with similar underlying AND similar strike characteristics
                moneyness = underlying / strike
                train_moneyness = train_data['underlying'] / strike
                
                # Combined price and moneyness similarity
                price_sim = 1 / (1 + np.abs(train_data['underlying'] - underlying) / underlying)
                moneyness_sim = 1 / (1 + np.abs(train_moneyness - moneyness))
                combined_sim = 0.7 * price_sim + 0.3 * moneyness_sim
                
                # Top 10 most similar
                top_indices = np.argsort(combined_sim)[-10:]
                top_ivs = train_data.loc[train_data.index[top_indices], col].dropna()
                
                if len(top_ivs) > 0:
                    if col not in predictions_ensemble:
                        predictions_ensemble[col] = []
                    
                    # Similarity-weighted average
                    top_similarities = combined_sim[top_indices[-len(top_ivs):]]
                    if top_similarities.sum() > 0:
                        top_similarities = top_similarities / top_similarities.sum()
                        sim_weighted_pred = np.average(top_ivs, weights=top_similarities)
                        predictions_ensemble[col].append(sim_weighted_pred)
    
    # ENSEMBLE: Combine all methods with mathematical constraints
    final_predictions = {}
    for col, pred_list in predictions_ensemble.items():
        if pred_list:
            # Remove outlier predictions within ensemble
            pred_array = np.array(pred_list)
            if len(pred_array) > 1:
                # Remove predictions > 2 std away from median
                median_pred = np.median(pred_array)
                std_pred = np.std(pred_array)
                valid_mask = np.abs(pred_array - median_pred) <= 2 * std_pred
                pred_array = pred_array[valid_mask]
            
            if len(pred_array) > 0:
                # Weighted ensemble: more weight to tighter tolerance predictions
                if len(pred_array) == 1:
                    final_predictions[col] = pred_array[0]
                else:
                    # Give more weight to first predictions (tighter tolerance)
                    weights = np.array([0.5, 0.3, 0.2][:len(pred_array)])
                    weights = weights / weights.sum()
                    final_predictions[col] = np.average(pred_array, weights=weights)
                
                # Apply mathematical moneyness-based adjustment
                strike = extract_strike(col)
                if strike:
                    moneyness = underlying / strike
                    
                    # Mathematical volatility smile adjustments based on finance theory
                    if 0.98 <= moneyness <= 1.02:  # Very close to ATM
                        final_predictions[col] *= 1.01  # Slight ATM premium
                    elif 0.95 <= moneyness <= 0.98 or 1.02 <= moneyness <= 1.05:  # Near ATM
                        final_predictions[col] *= 1.005  # Very slight adjustment
                    elif moneyness > 1.2:  # Deep ITM calls/OTM puts
                        final_predictions[col] *= 0.99  # Slight reduction
                    elif moneyness < 0.8:  # Deep OTM calls/ITM puts
                        final_predictions[col] *= 1.015  # Volatility smile wings
    
    return final_predictions

# STEP 5: ENHANCED MULTI-METHOD PREDICTION PIPELINE
print("\n=== STEP 5: ENHANCED MULTI-METHOD PREDICTION PIPELINE ===")

# Create a copy of test data to fill
filled_test = test_df.copy()

# Track prediction methods used
method_counts = {'enhanced_statistical': 0, 'enhanced_smile': 0, 'cross_validation': 0, 'fallback': 0}

# ENHANCEMENT: Add cross-validation based prediction for high-confidence estimates
def cross_validated_prediction(test_row, train_data, n_folds=3):
    """Use cross-validation to get more robust predictions"""
    underlying = test_row['underlying']
    
    # Find similar underlying prices
    tolerance = 0.02
    similar_mask = np.abs(train_data['underlying'] - underlying) / underlying < tolerance
    similar_data = train_data[similar_mask]
    
    if len(similar_data) < 10:  # Need enough data for CV
        return {}
    
    # Simple k-fold cross-validation
    fold_size = len(similar_data) // n_folds
    cv_predictions = {}
    
    for col in iv_cols:
        if col in similar_data.columns:
            fold_preds = []
            
            for fold in range(n_folds):
                start_idx = fold * fold_size
                end_idx = (fold + 1) * fold_size if fold < n_folds - 1 else len(similar_data)
                
                # Use other folds as training, current fold as validation
                train_indices = list(range(0, start_idx)) + list(range(end_idx, len(similar_data)))
                
                if len(train_indices) > 0:
                    fold_train = similar_data.iloc[train_indices]
                    valid_ivs = fold_train[col].dropna()
                    
                    if len(valid_ivs) > 0:
                        fold_preds.append(valid_ivs.median())
            
            if fold_preds:
                # Average across folds for stability
                cv_predictions[col] = np.mean(fold_preds)
    
    return cv_predictions

# Process each test row with multiple methods
for idx, row in test_df.iterrows():
    if idx % 1000 == 0:
        print(f"Processing row {idx}/{len(test_df)} with enhanced methods")
    
    # METHOD 1: Enhanced statistical approach (primary)
    enhanced_preds = enhanced_statistical_prediction(row, cleaned_train)
    
    # METHOD 2: Cross-validated predictions (for validation)
    cv_preds = cross_validated_prediction(row, cleaned_train)
    
    # METHOD 3: Enhanced volatility smile interpolation
    missing_call_strikes = []
    missing_put_strikes = []
    
    for col in test_iv_cols:
        if pd.isna(row[col]):
            strike = extract_strike(col)
            if col.startswith('call_'):
                missing_call_strikes.append(strike)
            else:
                missing_put_strikes.append(strike)
    
    # ENSEMBLE DECISION: Choose best prediction for each IV
    for col in test_iv_cols:
        if pd.isna(filled_test.loc[idx, col]):
            predictions_to_ensemble = []
            
            # Add enhanced statistical prediction
            if col in enhanced_preds:
                predictions_to_ensemble.append(enhanced_preds[col])
                method_counts['enhanced_statistical'] += 1
            
            # Add cross-validated prediction (if available and close to enhanced)
            if col in cv_preds and col in enhanced_preds:
                if abs(cv_preds[col] - enhanced_preds[col]) < 0.1:  # Consistency check
                    predictions_to_ensemble.append(cv_preds[col])
                    method_counts['cross_validation'] += 1
            
            # Choose final prediction
            if predictions_to_ensemble:
                if len(predictions_to_ensemble) == 1:
                    filled_test.loc[idx, col] = predictions_to_ensemble[0]
                else:
                    # Weighted ensemble: 70% enhanced, 30% CV
                    weights = [0.7, 0.3][:len(predictions_to_ensemble)]
                    weights = np.array(weights) / sum(weights)
                    filled_test.loc[idx, col] = np.average(predictions_to_ensemble, weights=weights)
    
    # Enhanced smile interpolation for remaining missing values
    current_row = filled_test.loc[idx]
    
    # Predict missing calls with enhanced method
    if missing_call_strikes:
        call_preds = predict_iv_for_row(current_row, missing_call_strikes, 'call')
        if isinstance(call_preds, dict):
            for strike, pred_iv in call_preds.items():
                col_name = f'call_iv_{int(strike)}'
                if col_name in filled_test.columns and pd.isna(filled_test.loc[idx, col_name]):
                    filled_test.loc[idx, col_name] = pred_iv
                    method_counts['enhanced_smile'] += 1
    
    # Predict missing puts with enhanced method
    if missing_put_strikes:
        put_preds = predict_iv_for_row(current_row, missing_put_strikes, 'put')
        if isinstance(put_preds, dict):
            for strike, pred_iv in put_preds.items():
                col_name = f'put_iv_{int(strike)}'
                if col_name in filled_test.columns and pd.isna(filled_test.loc[idx, col_name]):
                    filled_test.loc[idx, col_name] = pred_iv
                    method_counts['enhanced_smile'] += 1

print(f"Enhanced method usage: {method_counts}")

# MATHEMATICAL POST-PROCESSING: Global volatility surface smoothness
print("Applying global mathematical surface smoothness...")

def apply_global_surface_smoothness(filled_df):
    """Apply mathematical smoothness constraints across the entire surface"""
    
    for idx in filled_df.index:
        if idx % 2000 == 0:
            print(f"  Smoothing row {idx}/{len(filled_df)}")
        
        underlying_val = filled_df.loc[idx, 'underlying']
        
        # Process calls and puts separately
        for option_type in ['call', 'put']:
            iv_cols_type = [col for col in test_iv_cols if col.startswith(f'{option_type}_iv_')]
            
            # Get current IVs and strikes
            current_data = []
            for col in iv_cols_type:
                if col in filled_df.columns and not pd.isna(filled_df.loc[idx, col]):
                    strike = extract_strike(col)
                    iv = filled_df.loc[idx, col]
                    current_data.append((strike, iv, col))
            
            if len(current_data) >= 3:
                # Sort by strike
                current_data.sort(key=lambda x: x[0])
                strikes, ivs, cols = zip(*current_data)
                
                # Apply mathematical smoothness
                smoothed_ivs = list(ivs)
                
                # ENHANCEMENT: Use weighted moving average for smoothness
                window_size = min(3, len(strikes))
                for i in range(window_size//2, len(strikes) - window_size//2):
                    start_idx = max(0, i - window_size//2)
                    end_idx = min(len(strikes), i + window_size//2 + 1)
                    
                    # Weighted average based on strike distance
                    center_strike = strikes[i]
                    weights = []
                    values = []
                    
                    for j in range(start_idx, end_idx):
                        distance = abs(strikes[j] - center_strike)
                        weight = 1 / (1 + distance / center_strike)  # Inversely weighted by relative distance
                        weights.append(weight)
                        values.append(ivs[j])
                    
                    weights = np.array(weights)
                    weights = weights / weights.sum()
                    
                    smoothed_iv = np.average(values, weights=weights)
                    
                    # Only adjust if deviation is significant
                    if abs(smoothed_iv - ivs[i]) > 0.05:
                        smoothed_ivs[i] = 0.6 * ivs[i] + 0.4 * smoothed_iv
                
                # Update the dataframe
                for i, (strike, _, col) in enumerate(current_data):
                    filled_df.loc[idx, col] = smoothed_ivs[i]
    
    return filled_df

# Apply global smoothness
filled_test = apply_global_surface_smoothness(filled_test)

# STEP 6: ENHANCED FINAL VALIDATION WITH DYNAMIC BOUNDS
print("\n=== STEP 6: ENHANCED FINAL VALIDATION ===")

# Apply enhanced mathematical bounds
for col in test_iv_cols:
    if col in filled_test.columns:
        strike = extract_strike(col)
        
        for idx in filled_test.index:
            if not pd.isna(filled_test.loc[idx, col]):
                underlying_val = filled_test.loc[idx, 'underlying']
                moneyness = underlying_val / strike
                current_iv = filled_test.loc[idx, col]
                
                # DYNAMIC BOUNDS: Based on local data characteristics
                similar_tolerance = 0.05
                similar_mask = np.abs(cleaned_train['underlying'] - underlying_val) / underlying_val < similar_tolerance
                
                if similar_mask.any() and col in cleaned_train.columns:
                    local_ivs = cleaned_train.loc[similar_mask, col].dropna()
                    if len(local_ivs) > 0:
                        local_q25, local_q75 = np.percentile(local_ivs, [25, 75])
                        local_iqr = local_q75 - local_q25
                        
                        # Dynamic bounds based on local data
                        dynamic_lower = max(0.05, local_q25 - 2 * local_iqr)
                        dynamic_upper = min(3.0, local_q75 + 2 * local_iqr)
                    else:
                        # Fallback bounds
                        if moneyness > 1.25:
                            dynamic_lower, dynamic_upper = 0.06, 1.0
                        elif moneyness < 0.75:
                            dynamic_lower, dynamic_upper = 0.1, 2.5
                        else:
                            dynamic_lower, dynamic_upper = 0.08, 2.0
                else:
                    # Default moneyness-based bounds
                    if moneyness > 1.25:
                        dynamic_lower, dynamic_upper = 0.06, 1.0
                    elif moneyness < 0.75:
                        dynamic_lower, dynamic_upper = 0.1, 2.5
                    else:
                        dynamic_lower, dynamic_upper = 0.08, 2.0
                
                # Apply dynamic bounds
                filled_test.loc[idx, col] = np.clip(current_iv, dynamic_lower, dynamic_upper)

# Create final submission
final_submission = filled_test[submission_df.columns].copy()

# Ensure no NaNs remain
assert not final_submission.isna().any().any(), "Submission still contains NaN values!"

# Save submission
final_submission.to_csv("simple_statistical_submission.csv", index=False)
print(f"Submission saved with shape: {final_submission.shape}")