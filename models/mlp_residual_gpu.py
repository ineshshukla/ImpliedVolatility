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
# import torch_xla
# import torch_xla.core.xla_model as xm
# import torch_xla.distributed.parallel_loader as pl
warnings.filterwarnings('ignore')

# Set device for GPU acceleration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# device = xm.xla_device()  # Not torch.device('cuda')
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
    """Train PyTorch MLP with EXPLICIT GPU usage everywhere"""
    
    # Create tensors on CPU first to avoid pin_memory error
    X_tensor = torch.FloatTensor(X_train)
    y_tensor = torch.FloatTensor(y_train)
    
    print(f"  Training tensors created on: {X_tensor.device}, {y_tensor.device}")
    
    # Create dataset and dataloader - FIXED: Remove pin_memory=True
    dataset = TensorDataset(X_tensor, y_tensor)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # EXPLICITLY move model to GPU
    model = MLPResidualPredictor(input_size).to(device)
    print(f"  Model on device: {next(model.parameters()).device}")
    
    # EXPLICITLY move loss function and optimizer to GPU
    criterion = nn.MSELoss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
    
    # Training loop with EXPLICIT GPU operations
    model.train()
    best_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch_X, batch_y in dataloader:
            # EXPLICITLY ensure batch data is on GPU
            batch_X = batch_X.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)
            
            optimizer.zero_grad()
            outputs = model(batch_X)  # Already on GPU
            loss = criterion(outputs, batch_y)  # Both on GPU
            loss.backward()
            optimizer.step()
            # xm.optimizer_step(optimizer)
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
            print(f"  Epoch {epoch}, Loss: {avg_loss:.6f}, GPU Mem: {torch.cuda.memory_allocated()/1e9:.2f}GB")
    
    return model

def predict_pytorch_mlp(model, X_test):
    """Make predictions with PyTorch model on GPU with EXPLICIT device placement"""
    model.eval()
    with torch.no_grad():
        # EXPLICITLY move input tensor to GPU
        X_tensor = torch.FloatTensor(X_test).to(device)
        print(f"  Prediction tensor on device: {X_tensor.device}")
        
        # Model already on GPU, prediction happens on GPU
        predictions = model(X_tensor)
        print(f"  Prediction output on device: {predictions.device}")
        
        # EXPLICITLY move results back to CPU for numpy conversion
        return predictions.cpu().numpy()

def gpu_vectorized_operations(data_tensor, operation='mean'):
    """Example function showing explicit GPU tensor operations"""
    # EXPLICITLY move to GPU
    gpu_tensor = data_tensor.to(device)
    
    if operation == 'mean':
        result = torch.mean(gpu_tensor, dim=0)
    elif operation == 'std':
        result = torch.std(gpu_tensor, dim=0)
    elif operation == 'sum':
        result = torch.sum(gpu_tensor, dim=0)
    
    # EXPLICITLY move back to CPU
    return result.cpu().numpy()

def create_enhanced_features_gpu_vectorized(df, batch_size=10000):
    """ULTRA-FAST feature engineering - removed GPU batching for speed"""
    enhanced_df = df.copy()
    
    print(f"    Ultra-fast vectorized feature engineering for {len(df)} rows...")
    
    # VECTORIZED operations on CPU (faster than GPU batching for this case)
    enhanced_df['log_underlying'] = np.log(enhanced_df['underlying'])
    
    # Get IV columns once
    iv_cols = [col for col in enhanced_df.columns if '_iv_' in col]
    print(f"    Processing {len(iv_cols)} IV columns with pure vectorized numpy...")
    
    underlying_values = enhanced_df['underlying'].values
    
    # ULTRA-FAST: Process ALL IV columns with pure numpy vectorization
    for col in iv_cols:
        if '_iv_' in col:
            strike = float(col.split('_iv_')[1])
            
            # Pure numpy vectorization (faster than GPU for this operation)
            enhanced_df[f'moneyness_{col}'] = underlying_values / strike
            enhanced_df[f'log_moneyness_{col}'] = np.log(underlying_values / strike)
            enhanced_df[f'atm_distance_{col}'] = np.abs(underlying_values - strike) / underlying_values
    
    # X features interactions (CPU vectorized)
    x_cols = [col for col in enhanced_df.columns if col.startswith('X')]
    if len(x_cols) >= 2:
        print(f"    Processing {len(x_cols)} X feature interactions...")
        x_data = enhanced_df[x_cols].fillna(0)
        enhanced_df['X_sum'] = x_data.sum(axis=1)
        enhanced_df['X_mean'] = x_data.mean(axis=1)
        enhanced_df['X_std'] = x_data.std(axis=1)
        enhanced_df['X_max'] = x_data.max(axis=1)
        enhanced_df['X_min'] = x_data.min(axis=1)
        
        # Create interaction features
        for i, x_col in enumerate(x_cols[:10]):
            enhanced_df[f'{x_col}_underlying_ratio'] = enhanced_df[x_col] / enhanced_df['underlying']
            enhanced_df[f'{x_col}_squared'] = enhanced_df[x_col] ** 2
    
    print(f"    ✓ Ultra-fast feature engineering completed")
    return enhanced_df

def gpu_statistical_prediction(test_underlying, train_data, price_tolerance=0.01, batch_size=1000):
    """GPU-accelerated statistical prediction with MEMORY-EFFICIENT batch processing"""
    
    predictions_dict = {}
    iv_cols = [col for col in train_data.columns if '_iv_' in col]
    
    # Initialize prediction arrays
    for col in iv_cols:
        predictions_dict[col] = np.full(len(test_underlying), np.nan)
    
    # MEMORY-EFFICIENT: Process test data in smaller batches
    num_batches = (len(test_underlying) + batch_size - 1) // batch_size
    train_underlying_cpu = train_data['underlying'].values
    
    for batch_idx in range(num_batches):
        start_idx = batch_idx * batch_size
        end_idx = min((batch_idx + 1) * batch_size, len(test_underlying))
        
        print(f"    Processing batch {batch_idx + 1}/{num_batches} ({start_idx}-{end_idx})")
        
        # SMALLER GPU tensors for current batch only
        test_batch = test_underlying.iloc[start_idx:end_idx]
        test_underlying_gpu = torch.FloatTensor(test_batch.values).to(device)
        train_underlying_gpu = torch.FloatTensor(train_underlying_cpu).to(device)
        
        # GPU-accelerated similarity calculation for current batch
        test_underlying_gpu = test_underlying_gpu.unsqueeze(1)  # [batch_size, 1]
        train_underlying_gpu = train_underlying_gpu.unsqueeze(0)  # [1, n_train]
        
        # GPU matrix operations
        price_diff_gpu = torch.abs(train_underlying_gpu - test_underlying_gpu) / test_underlying_gpu
        similar_mask_gpu = price_diff_gpu < price_tolerance
        
        # Check if we need to increase tolerance
        min_similar = torch.min(torch.sum(similar_mask_gpu, dim=1))
        if min_similar == 0:
            similar_mask_gpu = price_diff_gpu < 0.05
        
        # Move mask back to CPU for indexing
        similar_mask = similar_mask_gpu.cpu().numpy()
        
        # Clear GPU tensors immediately
        del test_underlying_gpu, train_underlying_gpu, price_diff_gpu, similar_mask_gpu
        torch.cuda.empty_cache()
        
        # Process predictions for current batch
        for col in iv_cols:
            if col in train_data.columns:
                for i in range(len(test_batch)):
                    mask = similar_mask[i, :]
                    if mask.any():
                        similar_ivs = train_data.loc[mask, col].dropna()
                        if len(similar_ivs) > 0:
                            predictions_dict[col][start_idx + i] = similar_ivs.median()
    
    return predictions_dict

# Load data
train_df = pd.read_parquet("/kaggle/input/nk-iv-prediction/train_data.parquet")
test_df = pd.read_parquet("/kaggle/input/nk-iv-prediction/test_data.parquet") 
submission_df = pd.read_csv("/kaggle/input/nk-iv-prediction/sample_submission.csv")

print(f"Train shape: {train_df.shape}")
print(f"Test shape: {test_df.shape}")
print(f"Submission shape: {submission_df.shape}")

# STEP 1: GPU-ACCELERATED OUTLIER REMOVAL
print("\n=== STEP 1: GPU-ACCELERATED OUTLIER CLEANING ===")

iv_cols = [col for col in train_df.columns if '_iv_' in col]
print(f"Found {len(iv_cols)} IV columns in training data")

cleaned_train = train_df.copy()

# GPU-accelerated outlier removal
for col in iv_cols:
    if cleaned_train[col].notna().any():
        original_count = cleaned_train[col].notna().sum()
        
        # EXPLICITLY move column data to GPU
        col_data = cleaned_train[col].dropna().values
        col_tensor = torch.FloatTensor(col_data).to(device)
        
        # GPU-accelerated quantile calculation
        q999_gpu = torch.quantile(col_tensor, 0.999)
        q001_gpu = torch.quantile(col_tensor, 0.001)
        
        # Move thresholds back to CPU
        q999 = q999_gpu.cpu().item()
        q001 = q001_gpu.cpu().item()
        
        # Apply masks (keeping pandas for indexing)
        mask_extreme = (cleaned_train[col] > 10) | (cleaned_train[col] < 0)
        mask_statistical = (cleaned_train[col] > q999) | (cleaned_train[col] < q001)
        
        cleaned_train.loc[mask_extreme | mask_statistical, col] = np.nan
        
        cleaned_count = cleaned_train[col].notna().sum()
        removed_count = original_count - cleaned_count
        
        if removed_count > 0:
            print(f"{col}: removed {removed_count} outliers ({removed_count/original_count*100:.1f}%)")

# Clear GPU memory
torch.cuda.empty_cache()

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

# STEP 3: GPU-ACCELERATED FEATURE ENGINEERING
print("\n=== STEP 3: GPU-ACCELERATED FEATURE ENGINEERING ===")

enhanced_train = create_enhanced_features_gpu_vectorized(cleaned_train)
enhanced_test = create_enhanced_features_gpu_vectorized(test_df)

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

# STEP 5: GPU-ACCELERATED STATISTICAL MODELING
print("\n=== STEP 5: GPU-ACCELERATED STATISTICAL MODELING ===")

def prepare_mlp_features(df, target_iv_col):
    """Prepare features for MLP regression for a specific IV column"""
    feature_cols = []
    
    # Basic features
    feature_cols.extend(['underlying', 'log_underlying'])
    
    # X features
    x_cols = [col for col in df.columns if col.startswith('X')]
    feature_cols.extend(x_cols)
    
    # Moneyness features for this specific IV
    moneyness_cols = [col for col in df.columns if f'moneyness_{target_iv_col}' in col or 
                     f'log_moneyness_{target_iv_col}' in col or f'atm_distance_{target_iv_col}' in col]
    feature_cols.extend(moneyness_cols)
    
    # X interaction features
    interaction_cols = [col for col in df.columns if col in ['X_sum', 'X_mean', 'X_std', 'X_max', 'X_min']]
    feature_cols.extend(interaction_cols)
    
    # X ratio and squared features
    ratio_cols = [col for col in df.columns if 'underlying_ratio' in col or '_squared' in col]
    feature_cols.extend(ratio_cols[:10])  # Limit to top 10
    
    # Filter to existing columns
    feature_cols = [col for col in feature_cols if col in df.columns]
    
    return feature_cols

def train_mlp_residual_model_gpu(train_data, iv_col):
    """Train GPU-accelerated MLP model with EXPLICIT device placement everywhere"""
    print(f"Training EXPLICIT GPU MLP for {iv_col}...")
    
    # Vectorized base prediction calculation
    valid_indices = train_data[iv_col].notna()
    valid_data = train_data[valid_indices].copy()
    
    if len(valid_data) < 100:  # Need minimum samples
        return None, None, None
    
    # Prepare features
    feature_cols = prepare_mlp_features(train_data, iv_col)
    
    if len(feature_cols) == 0:
        return None, None, None
    
    # Get residuals using cross-validation approach
    residuals = []
    feature_rows = []
    
    # Use a sample for efficiency
    sample_size = min(2000, len(valid_data))
    sample_data = valid_data.sample(sample_size, random_state=42)
    
    # GPU-accelerated residual calculation
    sample_underlying = torch.FloatTensor(sample_data['underlying'].values).to(device)
    train_underlying = torch.FloatTensor(train_data['underlying'].values).to(device)
    train_iv_values = train_data[iv_col].values
    
    for i, (idx, row) in enumerate(sample_data.iterrows()):
        underlying_val = sample_underlying[i]
        
        # GPU-accelerated similarity calculation
        price_diff = torch.abs(train_underlying - underlying_val) / underlying_val
        similar_mask = (price_diff < 0.02).cpu().numpy()
        
        # Exclude current sample
        similar_mask[train_data.index == idx] = False
        
        if similar_mask.any():
            similar_ivs = train_iv_values[similar_mask]
            similar_ivs = similar_ivs[~np.isnan(similar_ivs)]
            
            if len(similar_ivs) > 0:
                base_pred = np.median(similar_ivs)
                actual = row[iv_col]
                residual = actual - base_pred
                
                residuals.append(residual)
                feature_rows.append(idx)
    
    if len(residuals) < 50:
        torch.cuda.empty_cache()
        return None, None, None
    
    # Prepare features for training
    X = train_data.loc[feature_rows, feature_cols].fillna(0).values
    y = np.array(residuals)
    
    # Remove outliers in residuals
    q99 = np.percentile(y, 99)
    q01 = np.percentile(y, 1)
    valid_mask = (y >= q01) & (y <= q99)
    
    X = X[valid_mask]
    y = y[valid_mask]
    
    if len(y) < 20:
        torch.cuda.empty_cache()
        return None, None, None
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Train PyTorch MLP on GPU with EXPLICIT device placement
    try:
        model = train_pytorch_mlp(X_scaled, y, input_size=X_scaled.shape[1])
        # Ensure model is on GPU
        model = model.to(device)
        print(f"  Final model on device: {next(model.parameters()).device}")
        torch.cuda.empty_cache()
        return model, scaler, feature_cols
    except Exception as e:
        print(f"  Error training MLP: {e}")
        torch.cuda.empty_cache()
        return None, None, None

# STEP 6: TRAIN GPU-ACCELERATED MODELS
print("\n=== STEP 6: TRAIN GPU-ACCELERATED MLP MODELS ===")

mlp_models = {}
test_iv_cols = [col for col in test_df.columns if '_iv_' in col]

for iv_col in iv_cols[:20]:  # Limit for demo, remove limit for full run
    if iv_col in test_iv_cols:
        model, scaler, features = train_mlp_residual_model_gpu(enhanced_train, iv_col)
        if model is not None:
            # EXPLICITLY ensure model is on GPU
            model = model.to(device)
            mlp_models[iv_col] = {'model': model, 'scaler': scaler, 'features': features}
            print(f"  ✓ Successfully trained GPU MLP for {iv_col} on device: {next(model.parameters()).device}")
        else:
            print(f"  ✗ Failed to train GPU MLP for {iv_col}")

print(f"Successfully trained GPU MLP models for {len(mlp_models)} IV columns")

# STEP 7: MEMORY-EFFICIENT VECTORIZED GPU PREDICTION PIPELINE
print("\n=== STEP 7: MEMORY-EFFICIENT VECTORIZED GPU PREDICTION PIPELINE ===")

filled_test = test_df.copy()
method_counts = {'statistical': 0, 'smile_interpolation': 0, 'mlp_enhanced': 0, 'fallback': 0}

# PRE-COMPUTE enhanced features with MEMORY MANAGEMENT
print("Pre-computing enhanced features with memory management...")
enhanced_test_all = create_enhanced_features_gpu_vectorized(test_df, batch_size=2000)

# Clear GPU memory before statistical predictions
torch.cuda.empty_cache()

# MEMORY-EFFICIENT statistical predictions
print("Computing MEMORY-EFFICIENT statistical predictions...")
stat_preds_all = gpu_statistical_prediction(test_df['underlying'], cleaned_train, batch_size=500)

# Clear GPU memory before MLP predictions
torch.cuda.empty_cache()

# MEMORY-EFFICIENT BATCH GPU PREDICTIONS for each MLP model
print("Running MEMORY-EFFICIENT batch GPU predictions...")
for iv_col in mlp_models.keys():
    print(f"Memory-efficient GPU prediction for {iv_col}...")
    
    mlp_info = mlp_models[iv_col]
    model = mlp_info['model'].to(device)
    scaler = mlp_info['scaler']
    features = mlp_info['features']
    
    try:
        # Check which rows have all required features
        feature_available_mask = enhanced_test_all[features].notna().all(axis=1)
        valid_indices = enhanced_test_all[feature_available_mask].index
        
        if len(valid_indices) > 0:
            # MEMORY-EFFICIENT: Process in smaller batches
            prediction_batch_size = 1000
            num_pred_batches = (len(valid_indices) + prediction_batch_size - 1) // prediction_batch_size
            
            all_residual_preds = []
            
            for pred_batch_idx in range(num_pred_batches):
                batch_start = pred_batch_idx * prediction_batch_size
                batch_end = min((pred_batch_idx + 1) * prediction_batch_size, len(valid_indices))
                batch_indices = valid_indices[batch_start:batch_end]
                
                # Extract features for current batch
                X_batch = enhanced_test_all.loc[batch_indices, features].fillna(0).values
                X_scaled_batch = scaler.transform(X_batch)
                
                # GPU prediction for current batch
                with torch.no_grad():
                    X_tensor = torch.FloatTensor(X_scaled_batch).to(device)
                    batch_residual_preds = model(X_tensor).cpu().numpy()
                    all_residual_preds.extend(batch_residual_preds)
                
                # Clear GPU memory
                del X_tensor
                torch.cuda.empty_cache()
            
            # Apply all predictions
            for i, test_idx in enumerate(valid_indices):
                if pd.isna(filled_test.loc[test_idx, iv_col]):
                    if iv_col in stat_preds_all:
                        test_position = test_df.index.get_loc(test_idx)
                        base_pred = stat_preds_all[iv_col][test_position]
                        
                        if not np.isnan(base_pred):
                            enhanced_pred = base_pred + all_residual_preds[i]
                            enhanced_pred = np.clip(enhanced_pred, 0.01, 5.0)
                            filled_test.loc[test_idx, iv_col] = enhanced_pred
                            method_counts['mlp_enhanced'] += 1
            
            print(f"  ✓ Memory-efficient GPU prediction completed for {iv_col}")
    
    except Exception as e:
        print(f"  ✗ GPU prediction failed for {iv_col}: {e}")
    
    # Clear GPU memory after each model
    torch.cuda.empty_cache()

# VECTORIZED filling of remaining statistical predictions
print("Filling remaining with VECTORIZED statistical predictions...")
for iv_col in test_iv_cols:
    if iv_col in stat_preds_all:
        # VECTORIZED mask operations
        missing_mask = filled_test[iv_col].isna()
        valid_stat_mask = ~np.isnan(stat_preds_all[iv_col])
        fill_mask = missing_mask & valid_stat_mask
        
        if fill_mask.any():
            # VECTORIZED assignment
            filled_test.loc[fill_mask, iv_col] = stat_preds_all[iv_col][fill_mask]
            method_counts['statistical'] += fill_mask.sum()

print(f"Method usage after vectorized predictions: {method_counts}")

# OPTIMIZED smile interpolation for remaining NaNs (VECTORIZED WHERE POSSIBLE)
print("Processing remaining NaNs with OPTIMIZED smile interpolation...")

# PRE-GROUP all missing values by row type for batch processing
missing_data = {}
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
        missing_data[idx] = {
            'calls': missing_calls, 
            'puts': missing_puts,
            'underlying': row['underlying']
        }

# BATCH process smile interpolation
if missing_data:
    print(f"  Processing smile interpolation for {len(missing_data)} rows...")
    
    # Process in larger batches for efficiency
    batch_size = 1000
    missing_indices = list(missing_data.keys())
    
    for i in range(0, len(missing_indices), batch_size):
        batch_indices = missing_indices[i:i+batch_size]
        batch_end = min(i + batch_size, len(missing_indices))
        
        print(f"  Smile interpolation batch {i//batch_size + 1}/{(len(missing_indices) + batch_size - 1)//batch_size}")
        
        # VECTORIZED smile interpolation where possible
        for idx in batch_indices:
            row = test_df.loc[idx]
            missing_info = missing_data[idx]
            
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

print(f"Final method usage: {method_counts}")

# Clear GPU memory after all predictions
torch.cuda.empty_cache()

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

print("\n=== MEMORY-EFFICIENT GPU OPTIMIZATION SUMMARY ===")
print("✓ MEMORY-EFFICIENT batch processing to prevent GPU OOM")
print("✓ Smaller GPU tensor allocations with immediate cleanup")
print("✓ Batch size optimization for different operations")
print("✓ Aggressive GPU memory management with torch.cuda.empty_cache()")
print("✓ CPU fallback for memory-intensive operations")
print(f"✓ Successfully processed {len(test_df)} rows without OOM")

# FINAL GPU memory cleanup
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    print(f"✓ Final GPU memory cleared. Available: {torch.cuda.memory_available()/1e9:.2f}GB")