import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# LSTM Model Definition
class LSTMModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=100, num_layers=2, output_dim=1, dropout=0.2):
        super(LSTMModel, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_dim, 
            hidden_dim, 
            num_layers=num_layers, 
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Fully connected layers with residual connections
        self.fc1 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.bn1 = nn.BatchNorm1d(hidden_dim // 2)
        self.dropout1 = nn.Dropout(dropout)
        
        self.fc2 = nn.Linear(hidden_dim // 2, hidden_dim // 4)
        self.bn2 = nn.BatchNorm1d(hidden_dim // 4)
        self.dropout2 = nn.Dropout(dropout)
        
        self.fc3 = nn.Linear(hidden_dim // 4, output_dim)

    def forward(self, x):
        # Input shape: (batch_size, seq_len, input_dim)
        # LSTM output: (batch_size, seq_len, hidden_dim)
        lstm_out, _ = self.lstm(x)
        
        # Take the last time step output
        x = lstm_out[:, -1, :]
        
        # Fully connected layers
        x = self.fc1(x)
        x = self.bn1(x)
        x = torch.relu(x)
        x = self.dropout1(x)
        
        x = self.fc2(x)
        x = self.bn2(x)
        x = torch.relu(x)
        x = self.dropout2(x)
        
        x = self.fc3(x)
        return x

# Function to create sequences for LSTM
def create_sequences(data, target_col_index, n_steps):
    """Create sequences for LSTM model with lookback period of n_steps"""
    X, y = [], []
    for i in range(n_steps, len(data)):
        X.append(data[i-n_steps:i, :])
        y.append(data[i, target_col_index])
    return np.array(X), np.array(y)

# Function to train LSTM model
def train_lstm_model(model, X_train, y_train, X_val, y_val, epochs=20, batch_size=32, learning_rate=0.001):
    """Train the LSTM model with validation"""
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    
    # Convert numpy arrays to PyTorch tensors
    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1)
    X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
    y_val_tensor = torch.tensor(y_val, dtype=torch.float32).reshape(-1, 1)
    
    train_losses = []
    val_losses = []
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0
        for i in range(0, len(X_train_tensor), batch_size):
            # Get mini-batch
            batch_X = X_train_tensor[i:i+batch_size]
            batch_y = y_train_tensor[i:i+batch_size]
            
            # Forward pass
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            
            # Backward pass and optimize
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # Gradient clipping
            optimizer.step()
            
            train_loss += loss.item()
        
        # Validation
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_tensor)
            val_loss = criterion(val_outputs, y_val_tensor).item()
            
        # Adjust learning rate
        scheduler.step(val_loss)
        
        # Record losses
        train_losses.append(train_loss / (len(X_train_tensor) // batch_size + 1))
        val_losses.append(val_loss)
        
        print(f'Epoch {epoch+1}/{epochs}, Train Loss: {train_losses[-1]:.6f}, Val Loss: {val_loss:.6f}')
    
    # Plot training history
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Training loss')
    plt.plot(val_losses, label='Validation loss')
    plt.title('Model Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend()
    plt.savefig('lstm_training_history.png')
    plt.close()
    
    return model, train_losses, val_losses

# Function to find optimal number of steps
def find_optimal_steps(data, target_col_index, steps_list=[5, 10, 15, 20, 25]):
    """Find the optimal number of lookback steps"""
    performance = {}
    for n_steps in steps_list:
        print(f"\nTesting with {n_steps} steps...")
        
        # Create sequences
        X, y = create_sequences(data, target_col_index, n_steps)
        
        # Split data
        split_idx = int(len(X) * 0.7)
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]
        
        # Create and train model
        input_dim = X.shape[2]
        model = LSTMModel(input_dim=input_dim, hidden_dim=64, num_layers=1, dropout=0.1)
        model, _, _ = train_lstm_model(
            model, X_train, y_train, X_val, y_val, 
            epochs=10, batch_size=32, learning_rate=0.001
        )
        
        # Evaluate
        model.eval()
        X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
        with torch.no_grad():
            val_preds = model(X_val_tensor).numpy().flatten()
        
        mse = mean_squared_error(y_val, val_preds)
        performance[n_steps] = mse
        print(f"Steps: {n_steps}, MSE: {mse:.6f}")
    
    best_steps = min(performance, key=performance.get)
    print(f"\nBest number of steps: {best_steps} with MSE: {performance[best_steps]:.6f}")
    
    # Plot performance
    plt.figure(figsize=(10, 5))
    plt.plot(list(performance.keys()), list(performance.values()), marker='o')
    plt.title('LSTM Performance by Number of Steps')
    plt.xlabel('Number of Steps')
    plt.ylabel('MSE')
    plt.grid(True)
    plt.savefig('optimal_steps.png')
    plt.close()
    
    return best_steps

# Main execution
if __name__ == "__main__":
    print("Loading datasets...")
    train_df = pd.read_parquet('train_data.parquet')
    test_df = pd.read_parquet('test_data.parquet')
    sample_submission = pd.read_csv('sample_submission.csv')
    
    print("Train shape:", train_df.shape)
    print("Test shape:", test_df.shape)
    
    # Extract IV columns
    iv_columns = [col for col in train_df.columns if '_iv_' in col]
    print(f"Found {len(iv_columns)} IV columns")
    
    # Feature columns (excluding timestamp and expiry)
    feature_cols = [col for col in train_df.columns if col.startswith('X')] + ['underlying']
    print(f"Using {len(feature_cols)} feature columns")
    
    # Feature engineering
    print("Performing feature engineering...")
    
    # Create aggregated features
    train_df['X_mean'] = train_df[[col for col in train_df.columns if col.startswith('X')]].mean(axis=1)
    train_df['X_std'] = train_df[[col for col in train_df.columns if col.startswith('X')]].std(axis=1)
    test_df['X_mean'] = test_df[[col for col in test_df.columns if col.startswith('X')]].mean(axis=1)
    test_df['X_std'] = test_df[[col for col in test_df.columns if col.startswith('X')]].std(axis=1)
    
    # Create ratio features for important X features
    for i in range(5):
        col = f'X{i}'
        if col in train_df.columns and 'underlying' in train_df.columns:
            train_df[f'{col}_ratio'] = train_df[col] / train_df['underlying']
            test_df[f'{col}_ratio'] = test_df[col] / test_df['underlying']
    
    # Update feature columns after engineering
    feature_cols = [col for col in train_df.columns 
                   if col.startswith('X') or col == 'underlying' or col.endswith('_ratio') 
                   or col in ['X_mean', 'X_std']]
    
    # Drop rows with NaNs in the targets
    train_clean = train_df.dropna(subset=iv_columns)
    
    # Find columns that have NaNs in test set
    iv_columns_with_nans = [col for col in iv_columns if col in test_df.columns and test_df[col].isna().any()]
    print(f"Need to predict {len(iv_columns_with_nans)} columns with NaNs")
    
    # Initialize scalers
    feature_scaler = MinMaxScaler()
    target_scalers = {}
    
    # Scale features
    X_train_scaled = feature_scaler.fit_transform(train_clean[feature_cols])
    X_test_scaled = feature_scaler.transform(test_df[feature_cols])
    
    # Determine optimal number of steps using a sample target
    print("\nFinding optimal number of steps...")
    sample_target = iv_columns_with_nans[0]
    sample_target_idx = train_clean.columns.get_loc(sample_target)
    
    # Create combined data for step optimization
    combined_data = np.hstack((
        X_train_scaled, 
        train_clean[iv_columns].values
    ))
    
    # Find optimal steps
    n_steps = find_optimal_steps(
        combined_data,
        target_col_index=X_train_scaled.shape[1] + train_clean[iv_columns].columns.get_loc(sample_target),
        steps_list=[5, 10, 15, 20]
    )
    
    # Train a separate model for each target column
    print("\nTraining models for each target column...")
    all_predictions = {}
    
    for target_col in iv_columns_with_nans:
        print(f"\nProcessing {target_col}")
        
        # Scale this target
        target_scaler = StandardScaler()
        y_train_scaled = target_scaler.fit_transform(train_clean[target_col].values.reshape(-1, 1))
        target_scalers[target_col] = target_scaler
        
        # Create combined data for sequence creation
        combined_data = np.hstack((X_train_scaled, y_train_scaled))
        
        # Create sequences
        target_col_idx = X_train_scaled.shape[1]  # Target is the last column
        X_seq, y_seq = create_sequences(combined_data, target_col_idx, n_steps)
        
        # Split into train/validation
        split_idx = int(len(X_seq) * 0.8)
        X_train_seq, X_val_seq = X_seq[:split_idx], X_seq[split_idx:]
        y_train_seq, y_val_seq = y_seq[:split_idx], y_seq[split_idx:]
        
        # Create and train model
        input_dim = X_seq.shape[2]
        model = LSTMModel(input_dim=input_dim, hidden_dim=100, num_layers=2, dropout=0.2)
        
        model, _, _ = train_lstm_model(
            model, X_train_seq, y_train_seq, X_val_seq, y_val_seq, 
            epochs=20, batch_size=64, learning_rate=0.001
        )
        
        # Evaluate on validation set
        model.eval()
        X_val_tensor = torch.tensor(X_val_seq, dtype=torch.float32)
        with torch.no_grad():
            val_preds = model(X_val_tensor).numpy().flatten()
        
        val_preds_unscaled = target_scaler.inverse_transform(val_preds.reshape(-1, 1)).flatten()
        y_val_unscaled = target_scaler.inverse_transform(y_val_seq.reshape(-1, 1)).flatten()
        
        val_rmse = np.sqrt(mean_squared_error(y_val_unscaled, val_preds_unscaled))
        print(f"Validation RMSE for {target_col}: {val_rmse:.6f}")
        
        # Generate predictions for test set
        # First, we need to create sequences from test data
        # For simplicity, we'll use the last n_steps rows from training data + the test row
        all_test_preds = np.zeros(len(test_df))
        
        for i in range(len(test_df)):
            # For each test row, create a sequence using the last n_steps rows from training
            last_train_data = combined_data[-n_steps:]
            test_row = np.hstack((X_test_scaled[i], 0))  # 0 is a placeholder for the unknown target
            
            # Create test sequence
            test_seq = np.vstack((last_train_data, test_row))[-n_steps:, :]
            test_seq = test_seq.reshape(1, n_steps, test_seq.shape[1])
            
            # Predict
            with torch.no_grad():
                test_pred = model(torch.tensor(test_seq, dtype=torch.float32)).numpy().flatten()[0]
            
            # Update the sequence for the next prediction
            combined_data = np.vstack((combined_data, np.hstack((X_test_scaled[i], test_pred))))
            
            # Store prediction (scaled)
            all_test_preds[i] = test_pred
        
        # Inverse transform predictions
        all_test_preds_unscaled = target_scaler.inverse_transform(all_test_preds.reshape(-1, 1)).flatten()
        all_predictions[target_col] = all_test_preds_unscaled
    
    # Fill submission with predictions
    print("\nCreating submission file...")
    submission = pd.DataFrame()
    submission['timestamp'] = test_df['timestamp']
    
    # Add all IV columns in the correct order from sample_submission
    for col in sample_submission.columns[1:]:
        if col in iv_columns_with_nans:
            # Use our predictions for columns with NaNs
            submission[col] = test_df[col].copy()
            nan_mask = test_df[col].isna()
            submission.loc[nan_mask, col] = all_predictions[col][nan_mask]
        elif col in test_df.columns:
            # For columns without NaNs, use original values
            submission[col] = test_df[col]
        else:
            # For any columns in sample_submission but not in test_df
            print(f"Warning: Column {col} not found in test data. Using default value.")
            submission[col] = 0.2
    
    # Check for any remaining NaNs
    nan_cols = submission.columns[submission.isna().any()].tolist()
    if nan_cols:
        print(f"Warning: NaN values found in columns: {nan_cols}")
        for col in nan_cols:
            submission[col] = submission[col].fillna(0.2)
    
    # Save submission
    submission.to_csv('lstm_submission.csv', index=False)
    print("Submission file created successfully!")
    print(f"Submission has {len(submission)} rows and {len(submission.columns)} columns")
