import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from scipy.signal import savgol_filter  # Add for Savitzky-Golay filter

# Then import PyTorch - this helps avoid circular imports
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from warnings import simplefilter
simplefilter(action="ignore", category=pd.errors.PerformanceWarning)

# Check for CUDA
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Reproducibility
def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

seed_everything()

# Custom Dataset
class IVPredictionDataset(Dataset):
    def __init__(self, features, targets):
        self.X = features
        self.y = targets

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# Enhanced MLP Regressor with learnable clipping via sigmoid activation
class ImprovedMLPRegressor(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=512, max_iv=5.0):
        super().__init__()
        self.max_iv = max_iv  # Maximum IV value for scaling sigmoid
        
        # Input layer
        self.input_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.25)
        )
        self.final_layer = nn.Sequential(
            nn.BatchNorm1d(output_dim),
            nn.Linear(output_dim, output_dim)
        )
                
        # Residual blocks
        self.res_block1 = self._make_residual_block(hidden_dim)
        self.res_block2 = self._make_residual_block(hidden_dim)
        
        # Output layer without activation (will apply scaled sigmoid later)
        self.output_layer = nn.Linear(hidden_dim, output_dim)
    
    def _make_residual_block(self, dim):
        return nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim)
        )
    
    def forward(self, x):
        # Input layer
        x = self.input_layer(x)
        
        # Residual connections
        residual = x
        x = self.res_block1(x)
        x = x + residual
        x = F.relu(x)
        
        residual = x
        x = self.res_block2(x)
        x = x + residual
        x = F.relu(x)
        
        # Output layer with scaled sigmoid for learnable clipping
        x = self.output_layer(x)
        
        # Apply scaled sigmoid activation: ensures output is between 0 and max_iv
        # and makes the clipping learnable rather than manual
        x = self.max_iv * torch.sigmoid(x)
        x = self.final_layer(x)
        
        return x

# Reload test set and sample submission
train_df= pd.read_parquet("/kaggle/input/nk-iv-prediction/train_data.parquet")
test_df = pd.read_parquet("/kaggle/input/nk-iv-prediction/test_data.parquet")
submission_df = pd.read_csv("/kaggle/input/nk-iv-prediction/sample_submission.csv")

print ("INITIAL NAN COUNT: ", test_df.isna().sum().sum())

# Extract feature columns (X0-X41 + underlying)
feature_cols = [col for col in train_df.columns if col.startswith("X")] + ["underlying"]

# Feature engineering: create additional features
train_df['X_mean'] = train_df[[col for col in train_df.columns if col.startswith('X')]].mean(axis=1)
train_df['X_std'] = train_df[[col for col in train_df.columns if col.startswith('X')]].std(axis=1)
test_df['X_mean'] = test_df[[col for col in test_df.columns if col.startswith('X')]].mean(axis=1)
test_df['X_std'] = test_df[[col for col in test_df.columns if col.startswith('X')]].std(axis=1)


# Add interaction features
for i in range(5):  # Add interactions for first 5 X features
    col = f'X{i}'
    if col in train_df.columns and 'underlying' in train_df.columns:
        train_df[f'{col}_ratio'] = train_df[col] / train_df['underlying']
        test_df[f'{col}_ratio'] = test_df[col] / test_df['underlying']

# Update feature columns
feature_cols = [col for col in train_df.columns 
                if col.startswith("X") or col == "underlying" or col.endswith("_ratio") 
                or col in ['X_mean', 'X_std']]

# Extract target columns (IVs only)
target_cols = [col for col in train_df.columns if "_iv_" in col]

# STEP 1: Compute quantile-based clipping limits instead of static values
print("Computing quantile-based clipping limits for each column...")
quantile_low = 0.01  # 1st percentile
quantile_high = 0.99  # 99th percentile

clip_limits = {}
for col in target_cols:
    # Skip columns with all NaN values
    if train_df[col].notna().any():
        # Calculate quantiles for this column
        q_low = max(0.0, train_df[col].quantile(quantile_low))
        q_high = min(5.0, train_df[col].quantile(quantile_high))
        
        # Store limits, ensuring they're reasonable
        clip_limits[col] = (q_low, q_high)
        print(f"Column {col}: clipping limits [{q_low:.4f}, {q_high:.4f}]")

# Apply quantile clipping
print("Clipping IV values based on quantiles...")
for col in target_cols:
    if col in clip_limits:
        low, high = clip_limits[col]
        # Store original stats for reporting
        before_min = train_df[col].min()
        before_max = train_df[col].max()
        
        # Clip based on quantiles
        train_df[col] = train_df[col].clip(low, high)
        
        # Report if clipping actually changed anything
        after_min = train_df[col].min()
        after_max = train_df[col].max()
        if before_min != after_min or before_max != after_max:
            print(f"Column {col}: clipped from range [{before_min:.4f}, {before_max:.4f}] to [{after_min:.4f}, {after_max:.4f}]")

# STEP 2: Identify predictable columns (those that exist in train_df)
predictable_cols = [col for col in target_cols if col in test_df.columns]
missing_cols = [col for col in test_df.columns if "_iv_" in col and col not in train_df.columns]
print(f"Predictable IV columns: {len(predictable_cols)}")
print(f"Missing IV columns (will use fallback): {len(missing_cols)}")

for col in predictable_cols:
    if "_iv_" in col:
        strike = float(col.split("_iv_")[1])
        test_df[f'log_moneyness_{col}'] = np.log(test_df['underlying'] / strike)
        train_df[f'log_moneyness_{col}'] = np.log(train_df['underlying'] / strike)

for col in predictable_cols:
    if "_iv_" in col:
        strike = float(col.split("_iv_")[1])
        test_df[f'money_delta_{col}'] = test_df['underlying'] - strike
        train_df[f'money_delta_{col}'] = train_df['underlying'] - strike

temp_submission = test_df.copy()

feature_cols += [f'log_moneyness_{col}' for col in predictable_cols]
feature_cols += [f'money_delta_{col}' for col in predictable_cols]

# Drop rows with NaNs in the target columns (for training only)
train_clean = train_df.dropna(subset=predictable_cols).copy()

# Create train/validation split for monitoring
train_idx, val_idx = train_test_split(
    range(len(train_clean)), test_size=0.15, random_state=42
)

# Standardize features
scaler = StandardScaler()
X_train = scaler.fit_transform(train_clean[feature_cols])

from sklearn.linear_model import Ridge
print("======================RIDGE START==============================")
print("Training Ridge regression model on predictable IV columns...")
ridge_model = Ridge(alpha=1.0)
ridge_model.fit(X_train, train_clean[predictable_cols])

# Also standardize targets for better training - RESTRICT TO PREDICTABLE COLUMNS ONLY
y_scaler = StandardScaler()
y_train_scaled = y_scaler.fit_transform(train_clean[predictable_cols])

# Convert to torch tensors and move to device
X_tensor = torch.tensor(X_train, dtype=torch.float32).to(device)
y_tensor = torch.tensor(y_train_scaled, dtype=torch.float32).to(device)

# Create tensors for validation (on device)
X_train_tensor = torch.tensor(X_train[train_idx], dtype=torch.float32).to(device)
y_train_tensor = torch.tensor(y_train_scaled[train_idx], dtype=torch.float32).to(device)
X_val_tensor = torch.tensor(X_train[val_idx], dtype=torch.float32).to(device)
y_val_tensor = torch.tensor(y_train_scaled[val_idx], dtype=torch.float32).to(device)

# Extract the same features used during training
X_test = scaler.transform(test_df[feature_cols])
X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)

# Prepare dataset and dataloader
train_dataset = IVPredictionDataset(X_train_tensor, y_train_tensor)
train_dataloader = DataLoader(train_dataset, batch_size=1024, shuffle=True)
val_dataset = IVPredictionDataset(X_val_tensor, y_val_tensor)
val_dataloader = DataLoader(val_dataset, batch_size=1024, shuffle=False)

# Initialize improved model, loss, optimizer - WITH CORRECT OUTPUT DIMENSION
model = ImprovedMLPRegressor(input_dim=X_tensor.shape[1], output_dim=len(predictable_cols)).to(device)
criterion = nn.SmoothL1Loss(beta=0.5)  # Beta controls the transition point
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

# Enhanced training loop with validation
def train_model_with_validation(model, train_loader, val_loader, criterion, optimizer, scheduler, epochs=20):
    history = {'train_loss': [], 'val_loss': []}
    best_val_loss = float('inf')
    best_model_state = None
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss = 0
        for batch_X, batch_y in train_loader:
            # No need to move batches to device as the dataset tensors are already on device
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            # Clip gradients to prevent explosion
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        history['train_loss'].append(train_loss)
        
        # Validation phase
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        history['val_loss'].append(val_loss)
        
        # Update learning rate
        prev_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        
        # Print with manual verbose behavior
        if current_lr != prev_lr:
            print(f"Learning rate reduced from {prev_lr} to {current_lr}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()
        
        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
    
    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    # Plot training history
    plt.figure(figsize=(10, 5))
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training History')
    plt.savefig('training_history.png')
    
    return history

# Train with validation
print("Training model with validation...")
history = train_model_with_validation(model, train_dataloader, val_dataloader, criterion, optimizer, scheduler, epochs=10)

# Predict
model.eval()
with torch.no_grad():
    raw_preds = model(X_test_tensor).cpu().numpy()

# Inverse transform predicted IVs
iv_preds = y_scaler.inverse_transform(raw_preds)

print("Generating Ridge predictions on test set...")
ridge_preds = ridge_model.predict(X_test)

print("Ensembling MLP and Ridge predictions...")
ensemble_preds = 1 * iv_preds + 0 * ridge_preds  # Adjust weights if needed

iv_preds = ensemble_preds  # Overwrite MLP output with ensemble

# Fill sample_submission.csv with correctly mapped predictions
filled_submission = submission_df.copy()
pred_col_to_idx = {col: i for i, col in enumerate(predictable_cols)}

# Group columns by option type (call/put) for smoothing
call_cols = [col for col in predictable_cols if col.startswith('c_iv_')]
put_cols = [col for col in predictable_cols if col.startswith('p_iv_')]

# Extract strike values for ordering
def get_strike(col):
    parts = col.split('_iv_')
    if len(parts) > 1:
        try:
            return float(parts[1])
        except ValueError:
            return 0.0
    return 0.0

# Sort columns by strike
call_cols_sorted = sorted(call_cols, key=get_strike)
put_cols_sorted = sorted(put_cols, key=get_strike)

# Apply post-prediction smoothing to enforce volatility surface consistency
print("Applying Savitzky-Golay smoothing for consistent volatility surface...")

# Process each row of test data
for i in range(len(test_df)):
    # Dictionary to collect predictions before smoothing
    row_preds = {}
    
    # Get predictions for this row
    for col in predictable_cols:
        if col in pred_col_to_idx:
            pred_idx = pred_col_to_idx[col]
            row_preds[col] = iv_preds[i, pred_idx]
    
    # Smooth call options
    if len(call_cols_sorted) >= 5:  # Need enough points to smooth
        call_strikes = [get_strike(col) for col in call_cols_sorted]
        call_values = [row_preds.get(col, np.nan) for col in call_cols_sorted]
        
        # Remove NaN values for smoothing
        valid_mask = ~np.isnan(call_values)
        if np.sum(valid_mask) >= 5:
            valid_strikes = np.array(call_strikes)[valid_mask]
            valid_values = np.array(call_values)[valid_mask]
            
            # Sort by strike
            sort_idx = np.argsort(valid_strikes)
            valid_strikes = valid_strikes[sort_idx]
            valid_values = valid_values[sort_idx]
            
            # Smooth
            smoothed_values = smooth_predictions(valid_values, valid_strikes)
            
            # Update predictions
            for j, col in enumerate(call_cols_sorted):
                if col in row_preds and j < len(valid_values):
                    row_preds[col] = smoothed_values[j]
    
    # Same for put options
    if len(put_cols_sorted) >= 5:
        # Similar logic for puts
        put_strikes = [get_strike(col) for col in put_cols_sorted]
        put_values = [row_preds.get(col, np.nan) for col in put_cols_sorted]
        
        # Remove NaN values for smoothing
        valid_mask = ~np.isnan(put_values)
        if np.sum(valid_mask) >= 5:
            valid_strikes = np.array(put_strikes)[valid_mask]
            valid_values = np.array(put_values)[valid_mask]
            
            # Sort by strike
            sort_idx = np.argsort(valid_strikes)
            valid_strikes = valid_strikes[sort_idx]
            valid_values = valid_values[sort_idx]
            
            # Smooth
            smoothed_values = smooth_predictions(valid_values, valid_strikes)
            
            # Update predictions
            for j, col in enumerate(put_cols_sorted):
                if col in row_preds and j < len(valid_values):
                    row_preds[col] = smoothed_values[j]
    
    # Apply smoothed predictions to missing values in test_df
    for col, value in row_preds.items():
        if col in temp_submission.columns and temp_submission.loc[i, col] is None:
            temp_submission.loc[i, col] = value

# Final check
assert not filled_submission.isna().any().any(), "Submission still contains NaN values"

# Save
filled_submission.to_csv("submission_deeznuts.csv", index=False)
print(f"Submission file created with {len(filled_submission)} rows and {len(filled_submission.columns)} columns")

# Calculate MSE on validation set as a performance indicator
with torch.no_grad():
    val_preds = model(X_val_tensor).cpu().numpy()
    val_preds_unscaled = y_scaler.inverse_transform(val_preds)
    y_val_unscaled = y_scaler.inverse_transform(y_val_tensor.cpu().numpy())
    
    # Calculate RMSE per column - FIXED: Use predictable_cols instead of target_cols
    for i, col in enumerate(predictable_cols):
        mse = np.mean((val_preds_unscaled[:, i] - y_val_unscaled[:, i])**2)
        rmse = np.sqrt(mse)
        print(f"Validation RMSE for {col}: {rmse:.6f}")
    
    # Overall RMSE
    overall_mse = np.mean((val_preds_unscaled - y_val_unscaled)**2)
    overall_rmse = np.sqrt(overall_mse)
    print(f"Overall validation RMSE: {overall_rmse:.6f}")

# Add code to verify test_df and submission_df relationship
print("\n==== DATA STRUCTURE VERIFICATION ====")
test_iv_cols = [col for col in test_df.columns if "_iv_" in col]
submission_iv_cols = [col for col in submission_df.columns if "_iv_" in col]

print(f"Test dataframe shape: {test_df.shape}")
print(f"Submission dataframe shape: {submission_df.shape}")
print(f"IV columns in test: {len(test_iv_cols)}")
print(f"IV columns in submission: {len(submission_iv_cols)}")

# Check if columns match between test and submission
columns_match = sorted(submission_iv_cols) == sorted(test_iv_cols)
print(f"IV columns match between test and submission: {columns_match}")

# Count NaNs in test_df
nan_count = test_df[test_iv_cols].isna().sum().sum()
print(f"Total NaNs to predict in test_df: {nan_count}")

# CORRECT SUBMISSION CREATION
print("\n==== CREATING CORRECT SUBMISSION ====")

# Fill NaNs in test_df with our predictions - FIXED: Use correct column mapping
print("Filling NaN values with model predictions...")
# Create a mapping from target column names to prediction indices
pred_col_to_idx = {col: i for i, col in enumerate(predictable_cols)}

for col in predictable_cols:
    if col in temp_submission.columns:
        mask = temp_submission[col].isna()
        if mask.any():
            pred_idx = pred_col_to_idx[col]
            print(f"Filling {mask.sum()} NaNs in column {col}")
            temp_submission.loc[mask, col] = iv_preds[mask.values, pred_idx]

            # STEP 4: Normalize IV values post-prediction
            # Ensure all predicted values are in a realistic range
            temp_submission.loc[mask, col] = temp_submission.loc[mask, col].clip(0.0, 5.0)

# Check for any remaining NaNs in IV columns
test_iv_cols = [col for col in temp_submission.columns if "_iv_" in col]
remaining_nans = temp_submission[test_iv_cols].isna().sum().sum()
if remaining_nans > 0:
    # When handling remaining NaNs, also fix the index mapping
    for col in test_iv_cols:
        col_nan_count = temp_submission[col].isna().sum()
        if col_nan_count > 0:
            if col in submission_df.columns:
                # For columns in sample_submission, use those values 
                temp_submission[col] = submission_df[col]
                print(f"Filled {col} using sample_submission.csv (fallback)")
            elif col in pred_col_to_idx:
                # If it's a predictable column but still has NaNs
                pred_idx = pred_col_to_idx[col]
                col_mean = np.nanmean(iv_preds[:, pred_idx])
                col_mean = np.clip(col_mean, 0.0, 5.0)  # Also clip the mean
                temp_submission[col] = temp_submission[col].fillna(col_mean)
                print(f"Filled {col} with mean prediction: {col_mean:.4f}")
            else:
                # For missing columns not in training data
                print(f"Column {col} not in training data, using fallback value")
                temp_submission[col] = temp_submission[col].fillna(0.2)

# IMPORTANT: Now extract only the columns needed for the final submission
final_submission = temp_submission[submission_df.columns].copy()
print(f"Extracted {len(final_submission.columns)} columns for final submission")

for col in final_submission.columns:
    if "_iv_" in col and col in clip_limits:
        low, high = clip_limits[col]
        final_submission[col] = final_submission[col].clip(low, high)
        
# Final check that submission has the correct format
assert final_submission.shape[1] == submission_df.shape[1], \
    f"Column count mismatch: final submission has {final_submission.shape[1]} columns, expected {submission_df.shape[1]}"

# Save the corrected submission
final_submission.to_csv("subwithfourzeroes.csv", index=False)
print(f"Improved submission created with {len(final_submission)} rows and {len(final_submission.columns)} columns")
print("Using test_df (filtered to submission columns) with NaNs filled by model predictions")
