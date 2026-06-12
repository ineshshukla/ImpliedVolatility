import numpy as np
import pandas as pd
from scipy import interpolate
from scipy.optimize import minimize_scalar
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
import warnings
warnings.filterwarnings('ignore')

# Set device for GPU acceleration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name()}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

def seed_everything(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

seed_everything()

# Custom PyTorch MLP for residual prediction
class MLPResidualPredictor(nn.Module):
    def __init__(self, input_size, hidden_sizes=[128, 64, 32], dropout_rate=0.2):
        super(MLPResidualPredictor, self).__init__()
        
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.BatchNorm1d(hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout_rate)
            ])
            prev_size = hidden_size
        
        # Output layer
        layers.append(nn.Linear(prev_size, 1))
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.network(x).squeeze()

def train_pytorch_mlp(X_train, y_train, input_size, epochs=200, batch_size=256, lr=0.001):
    """Train PyTorch MLP with GPU acceleration"""
    
    # Convert to tensors and move to GPU
    X_tensor = torch.FloatTensor(X_train).to(device)
    y_tensor = torch.FloatTensor(y_train).to(device)
    
    # Create dataset and dataloader
    dataset = TensorDataset(X_tensor, y_tensor)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Initialize model
    model = MLPResidualPredictor(input_size).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
    
    # Training loop
    model.train()
    best_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch_X, batch_y in dataloader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        
        avg_loss = epoch_loss / len(dataloader)
        scheduler.step(avg_loss)
        
        # Early stopping
        if avg_loss < best_loss:
            best_loss = avg_loss
            patience_counter = 0
        else:
            patience_counter += 1
            
        if patience_counter >= 20:
            break
            
        if epoch % 50 == 0:
            print(f"  Epoch {epoch}, Loss: {avg_loss:.6f}")
    
    return model

def predict_pytorch_mlp(model, X_test):
    """Make predictions with PyTorch model on GPU"""
    model.eval()
    with torch.no_grad():
        X_tensor = torch.FloatTensor(X_test).to(device)
        predictions = model(X_tensor)
        return predictions.cpu().numpy()

# Vectorized feature engineering
def create_enhanced_features_vectorized(df):
    """Vectorized feature engineering using pandas operations"""
    enhanced_df = df.copy()
    
    # Vectorized basic features
    enhanced_df['log_underlying'] = np.log(enhanced_df['underlying'])
    
    # Get IV columns
    iv_cols = [col for col in enhanced_df.columns if '_iv_' in col]
    
    # Vectorized moneyness features
    strikes_dict = {}
    for col in iv_cols:
        if '_iv_' in col:
            strike = float(col.split('_iv_')[1])
            strikes_dict[col] = strike
            
            # Vectorized moneyness calculations
            enhanced_df[f'moneyness_{col}'] = enhanced_df['underlying'] / strike
            enhanced_df[f'log_moneyness_{col}'] = np.log(enhanced_df['underlying'] / strike)
            enhanced_df[f'atm_distance_{col}'] = np.abs(enhanced_df['underlying'] - strike) / enhanced_df['underlying']
    
    # X features interactions (vectorized)
    x_cols = [col for col in enhanced_df.columns if col.startswith('X')]
    if len(x_cols) >= 2:
        x_data = enhanced_df[x_cols]
        enhanced_df['X_sum'] = x_data.sum(axis=1)
        enhanced_df['X_mean'] = x_data.mean(axis=1)
        enhanced_df['X_std'] = x_data.std(axis=1)
        enhanced_df['X_max'] = x_data.max(axis=1)
        enhanced_df['X_min'] = x_data.min(axis=1)
        
        # Create interaction features (top 10)
        for i, x_col in enumerate(x_cols[:10]):
            enhanced_df[f'{x_col}_underlying_ratio'] = enhanced_df[x_col] / enhanced_df['underlying']
            enhanced_df[f'{x_col}_squared'] = enhanced_df[x_col] ** 2
    
    return enhanced_df

# Load data
train_df = pd.read_parquet("/kaggle/input/nk-iv-prediction/train_data.parquet")
test_df = pd.read_parquet("/kaggle/input/nk-iv-prediction/test_data.parquet") 
submission_df = pd.read_csv("/kaggle/input/nk-iv-prediction/sample_submission.csv")

print(f"Train shape: {train_df.shape}")
print(f"Test shape: {test_df.shape}")
print(f"Submission shape: {submission_df.shape}")

# STEP 1: VECTORIZED OUTLIER REMOVAL
print("\n=== STEP 1: VECTORIZED OUTLIER CLEANING ===")

iv_cols = [col for col in train_df.columns if '_iv_' in col]
print(f"Found {len(iv_cols)} IV columns in training data")

cleaned_train = train_df.copy()

# Vectorized outlier removal
for col in iv_cols:
    original_count = cleaned_train[col].notna().sum()
    
    # Vectorized outlier masks
    mask_extreme = (cleaned_train[col] > 10) | (cleaned_train[col] < 0)
    
    if cleaned_train[col].notna().any():
        q999 = cleaned_train[col].quantile(0.999)
        q001 = cleaned_train[col].quantile(0.001)
        mask_statistical = (cleaned_train[col] > q999) | (cleaned_train[col] < q001)
        
        # Apply masks
        cleaned_train.loc[mask_extreme | mask_statistical, col] = np.nan
    else:
        cleaned_train.loc[mask_extreme, col] = np.nan
    
    cleaned_count = cleaned_train[col].notna().sum()
    removed_count = original_count - cleaned_count
    
    if removed_count > 0:
        print(f"{col}: removed {removed_count} outliers ({removed_count/original_count*100:.1f}%)")

# STEP 2: STRUCTURAL ANALYSIS
print("\n=== STEP 2: STRUCTURAL ANALYSIS ===")

def extract_strike(col_name):
    if '_iv_' in col_name:
        return float(col_name.split('_iv_')[1])
    return None

call_cols = [col for col in iv_cols if col.startswith('call_iv_')]
put_cols = [col for col in iv_cols if col.startswith('put_iv_')]

call_strikes = sorted([extract_strike(col) for col in call_cols])
put_strikes = sorted([extract_strike(col) for col in put_cols])

print(f"Call strikes range: {min(call_strikes)} to {max(call_strikes)}")
print(f"Put strikes range: {min(put_strikes)} to {max(put_strikes)}")

# STEP 3: VECTORIZED FEATURE ENGINEERING
print("\n=== STEP 3: VECTORIZED FEATURE ENGINEERING ===")

enhanced_train = create_enhanced_features_vectorized(cleaned_train)
enhanced_test = create_enhanced_features_vectorized(test_df)

print(f"Enhanced train shape: {enhanced_train.shape}")
print(f"Enhanced test shape: {enhanced_test.shape}")

# STEP 4: VOLATILITY SMILE FUNCTIONS (keeping scipy for stability)
def fit_volatility_smile(underlying_price, strikes, ivs, option_type='call'):
    """Fit a volatility smile using polynomial interpolation with extrapolation"""
    valid_mask = ~np.isnan(ivs)
    valid_strikes = np.array(strikes)[valid_mask]
    valid_ivs = np.array(ivs)[valid_mask]
    
    if len(valid_strikes) < 2:
        return None
    
    log_moneyness = np.log(valid_strikes / underlying_price)
    
    try:
        poly_coeffs = np.polyfit(log_moneyness, valid_ivs, deg=min(3, len(valid_strikes)-1))
        return np.poly1d(poly_coeffs)
    except:
        return None

def predict_iv_for_row(row, target_strikes, option_type='call'):
    """Predict IV for a single row using volatility smile interpolation"""
    underlying = row['underlying']
    
    if option_type == 'call':
        relevant_cols = [col for col in call_cols if col in row.index]
    else:
        relevant_cols = [col for col in put_cols if col in row.index]
    
    strikes = [extract_strike(col) for col in relevant_cols]
    ivs = [row[col] for col in relevant_cols]
    
    smile_func = fit_volatility_smile(underlying, strikes, ivs, option_type)
    
    if smile_func is None:
        valid_ivs = [iv for iv in ivs if not np.isnan(iv)]
        return np.median(valid_ivs) if valid_ivs else 0.2
    
    predictions = {}
    for strike in target_strikes:
        log_moneyness = np.log(strike / underlying)
        pred_iv = smile_func(log_moneyness)
        pred_iv = np.clip(pred_iv, 0.01, 5.0)
        predictions[strike] = pred_iv
    
    return predictions

# STEP 5: VECTORIZED STATISTICAL APPROACH
print("\n=== STEP 5: VECTORIZED STATISTICAL MODELING ===")

def vectorized_statistical_prediction(test_underlying, train_data, price_tolerance=0.01):
    """Vectorized statistical approach for multiple test samples"""
    predictions_dict = {}
    
    # Vectorized similarity calculation
    price_diff_matrix = np.abs(train_data['underlying'].values[:, None] - test_underlying.values) / test_underlying.values
    similar_mask = price_diff_matrix < price_tolerance
    
    # If not enough similar samples, increase tolerance
    if similar_mask.sum(axis=0).min() == 0:
        price_tolerance = 0.05
        similar_mask = price_diff_matrix < price_tolerance
    
    for col in iv_cols:
        if col in train_data.columns:
            col_predictions = []
            for i, test_val in enumerate(test_underlying):
                mask = similar_mask[:, i]
                if mask.any():
                    similar_ivs = train_data.loc[mask, col].dropna()
                    if len(similar_ivs) > 0:
                        col_predictions.append(similar_ivs.median())
                    else:
                        col_predictions.append(np.nan)
                else:
                    col_predictions.append(np.nan)
            predictions_dict[col] = np.array(col_predictions)
    
    return predictions_dict

# STEP 6: GPU-ACCELERATED MLP RESIDUAL MODELING
print("\n=== STEP 6: GPU-ACCELERATED MLP RESIDUAL MODELING ===")

def train_mlp_residual_model_gpu(train_data, iv_col):
    """Train GPU-accelerated MLP model to predict residuals for a specific IV column"""
    print(f"Training GPU MLP for {iv_col}...")
    
    # Vectorized base prediction calculation
    valid_indices = train_data[iv_col].notna()
    valid_data = train_data[valid_indices].copy()
    
    if len(valid_data) < 100:
        return None, None, None
    
    # Prepare features
    feature_cols = prepare_mlp_features(train_data, iv_col)
    
    if len(feature_cols) == 0:
        return None, None, None
    
    # VECTORIZED residual calculation using broadcasting
    sample_size = min(3000, len(valid_data))
    sample_data = valid_data.sample(sample_size, random_state=42)
    
    # Vectorized similarity calculation for all samples at once
    underlying_values = sample_data['underlying'].values
    train_underlying = train_data['underlying'].values
    
    # Broadcasting: (n_sample, 1) - (1, n_train) = (n_sample, n_train)
    price_diff_matrix = np.abs(underlying_values[:, None] - train_underlying[None, :])
    price_tolerance = 0.02
    similar_mask = price_diff_matrix < (price_tolerance * underlying_values[:, None])
    
    residuals = []
    feature_rows = []
    
    for i, idx in enumerate(sample_data.index):
        # Get similar samples for this row
        similar_indices = train_data.index[similar_mask[i] & (train_data.index != idx)]
        
        if len(similar_indices) > 0:
            # Vectorized median calculation
            similar_ivs = train_data.loc[similar_indices, iv_col].dropna()
            if len(similar_ivs) > 0:
                base_pred = similar_ivs.median()
                actual = sample_data.loc[idx, iv_col]
                residual = actual - base_pred
                
                residuals.append(residual)
                feature_rows.append(idx)
    
    if len(residuals) < 50:
        return None, None, None
    
    # Vectorized feature preparation
    X = train_data.loc[feature_rows, feature_cols].fillna(0).values
    y = np.array(residuals)
    
    # Vectorized outlier removal
    q99, q01 = np.percentile(y, [99, 1])
    valid_mask = (y >= q01) & (y <= q99)
    
    X = X[valid_mask]
    y = y[valid_mask]
    
    if len(y) < 20:
        return None, None, None
    
    # Scale features and move to GPU immediately
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Train PyTorch MLP on GPU with proper device management
    try:
        model = train_pytorch_mlp(X_scaled, y, input_size=X_scaled.shape[1])
        # Keep model on GPU
        model = model.to(device)
        return model, scaler, feature_cols
    except Exception as e:
        print(f"  Error training MLP: {e}")
        return None, None, None

# Train GPU-accelerated MLP models
print("Training GPU-accelerated MLP residual models...")
mlp_models = {}
test_iv_cols = [col for col in test_df.columns if '_iv_' in col]

# VECTORIZED model training - train all models and keep on GPU
for iv_col in iv_cols:  # Remove limit for full training
    if iv_col in test_iv_cols:
        model, scaler, features = train_mlp_residual_model_gpu(enhanced_train, iv_col)
        if model is not None:
            # Ensure model stays on GPU
            model = model.to(device)
            model.eval()  # Set to evaluation mode
            mlp_models[iv_col] = {'model': model, 'scaler': scaler, 'features': features}
            print(f"  ✓ Successfully trained GPU MLP for {iv_col}")
        else:
            print(f"  ✗ Failed to train GPU MLP for {iv_col}")

print(f"Successfully trained GPU MLP models for {len(mlp_models)} IV columns")

# STEP 7: FULLY VECTORIZED GPU PREDICTION PIPELINE
print("\n=== STEP 7: FULLY VECTORIZED GPU PREDICTION PIPELINE ===")

filled_test = test_df.copy()
method_counts = {'statistical': 0, 'smile_interpolation': 0, 'mlp_enhanced': 0, 'fallback': 0}

# PRE-COMPUTE all enhanced features for test set (vectorized)
print("Pre-computing enhanced features for all test data...")
enhanced_test_all = create_enhanced_features_vectorized(test_df)

# VECTORIZED statistical predictions for ALL test data at once
print("Computing vectorized statistical predictions...")
stat_preds_all = vectorized_statistical_prediction(test_df['underlying'], cleaned_train)

# BATCH GPU PREDICTIONS for each MLP model
print("Running batch GPU predictions...")
for iv_col in mlp_models.keys():
    print(f"Batch GPU prediction for {iv_col}...")
    
    mlp_info = mlp_models[iv_col]
    model = mlp_info['model'].to(device)  # Ensure on GPU
    scaler = mlp_info['scaler']
    features = mlp_info['features']
    
    try:
        # Check which rows have all required features
        feature_available_mask = enhanced_test_all[features].notna().all(axis=1)
        valid_indices = enhanced_test_all[feature_available_mask].index
        
        if len(valid_indices) > 0:
            # VECTORIZED feature extraction for all valid rows
            X_batch = enhanced_test_all.loc[valid_indices, features].fillna(0).values
            X_scaled_batch = scaler.transform(X_batch)
            
            # BATCH GPU PREDICTION for all rows at once
            with torch.no_grad():
                X_tensor = torch.FloatTensor(X_scaled_batch).to(device)
                residual_preds = model(X_tensor).cpu().numpy()
            
            # Apply predictions vectorized
            for i, test_idx in enumerate(valid_indices):
                if pd.isna(filled_test.loc[test_idx, iv_col]):
                    # Get base statistical prediction
                    if iv_col in stat_preds_all:
                        test_position = test_df.index.get_loc(test_idx)
                        base_pred = stat_preds_all[iv_col][test_position]
                        
                        if not np.isnan(base_pred):
                            # Add GPU-predicted residual
                            enhanced_pred = base_pred + residual_preds[i]
                            enhanced_pred = np.clip(enhanced_pred, 0.01, 5.0)
                            filled_test.loc[test_idx, iv_col] = enhanced_pred
                            method_counts['mlp_enhanced'] += 1
            
            print(f"  ✓ GPU batch predicted {len(valid_indices)} rows for {iv_col}")
    
    except Exception as e:
        print(f"  ✗ GPU batch prediction failed for {iv_col}: {e}")

# Fill remaining with statistical predictions (vectorized)
print("Filling remaining with vectorized statistical predictions...")
for iv_col in test_iv_cols:
    if iv_col in stat_preds_all:
        # Vectorized filling of missing values
        missing_mask = filled_test[iv_col].isna()
        valid_stat_mask = ~np.isnan(stat_preds_all[iv_col])
        fill_mask = missing_mask & valid_stat_mask
        
        if fill_mask.any():
            filled_test.loc[fill_mask, iv_col] = stat_preds_all[iv_col][fill_mask]
            method_counts['statistical'] += fill_mask.sum()

# VECTORIZED smile interpolation for remaining NaNs
print("Processing remaining NaNs with vectorized smile interpolation...")

# Group missing values by row for efficient processing
missing_by_row = {}
for idx, row in test_df.iterrows():
    missing_calls = []
    missing_puts = []
    
    for col in test_iv_cols:
        if pd.isna(filled_test.loc[idx, col]):
            strike = extract_strike(col)
            if col.startswith('call_'):
                missing_calls.append(strike)
            else:
                missing_puts.append(strike)
    
    if missing_calls or missing_puts:
        missing_by_row[idx] = {'calls': missing_calls, 'puts': missing_puts}

# Process missing values in batches
batch_size = 500
missing_indices = list(missing_by_row.keys())

for i in range(0, len(missing_indices), batch_size):
    batch_indices = missing_indices[i:i+batch_size]
    print(f"  Smile interpolation batch {i//batch_size + 1}/{(len(missing_indices) + batch_size - 1)//batch_size}")
    
    for idx in batch_indices:
        row = test_df.loc[idx]
        missing_info = missing_by_row[idx]
        
        # Predict missing calls
        if missing_info['calls']:
            call_preds = predict_iv_for_row(row, missing_info['calls'], 'call')
            if isinstance(call_preds, dict):
                for strike, pred_iv in call_preds.items():
                    col_name = f'call_iv_{int(strike)}'
                    if col_name in filled_test.columns and pd.isna(filled_test.loc[idx, col_name]):
                        filled_test.loc[idx, col_name] = pred_iv
                        method_counts['smile_interpolation'] += 1
        
        # Predict missing puts
        if missing_info['puts']:
            put_preds = predict_iv_for_row(row, missing_info['puts'], 'put')
            if isinstance(put_preds, dict):
                for strike, pred_iv in put_preds.items():
                    col_name = f'put_iv_{int(strike)}'
                    if col_name in filled_test.columns and pd.isna(filled_test.loc[idx, col_name]):
                        filled_test.loc[idx, col_name] = pred_iv
                        method_counts['smile_interpolation'] += 1

print(f"Method usage: {method_counts}")

# STEP 8: FINAL VALIDATION AND CLEANUP
print("\n=== STEP 8: FINAL VALIDATION ===")

remaining_nans = filled_test[test_iv_cols].isna().sum().sum()
print(f"Remaining NaNs: {remaining_nans}")

if remaining_nans > 0:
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
final_submission.to_csv("gpu_optimized_mlp_submission.csv", index=False)
print(f"Submission saved with shape: {final_submission.shape}")

print("\n=== GPU OPTIMIZATION SUMMARY ===")
print("✓ PyTorch MLP models with full GPU acceleration")
print("✓ Vectorized feature engineering using pandas/numpy")
print("✓ Batch GPU predictions for all models")
print("✓ Vectorized statistical predictions")
print("✓ GPU tensor operations with proper device management")
print("✓ Batch processing for smile interpolation")
print(f"✓ Successfully trained {len(mlp_models)} GPU-accelerated models")
print(f"✓ Device used: {device}")

# Aggressive GPU memory management
if torch.cuda.is_available():
    # Move all models to CPU before cleanup to free GPU memory
    for iv_col in mlp_models.keys():
        mlp_models[iv_col]['model'] = mlp_models[iv_col]['model'].cpu()
    
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    print("✓ GPU memory aggressively cleared")