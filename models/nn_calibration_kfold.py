import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import time
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

class Config:
    """Configuration class for model parameters and training settings"""
    # Data settings
    n_steps = 10             # Number of lookback steps for sequence data
    train_ratio = 0.7        # Ratio of data used for training
    val_ratio = 0.15         # Ratio of data used for validation
    
    # Model settings
    input_dim = None         # Will be determined based on data
    hidden_dim = 128         # Hidden dimension for LSTM and dense layers
    num_layers = 2           # Number of LSTM layers
    dropout_rate = 0.2       # Dropout rate
    
    # Training settings
    batch_size = 64          # Batch size
    epochs = 50              # Maximum epochs
    learning_rate = 0.001    # Learning rate
    weight_decay = 1e-5      # L2 regularization
    early_stopping = 10      # Early stopping patience
    
    # Device settings
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class LSTMModel(nn.Module):
    """LSTM model for IV prediction"""
    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout_rate=0.2):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size, 
            hidden_size, 
            num_layers=num_layers, 
            batch_first=True,
            dropout=dropout_rate if num_layers > 1 else 0
        )
        
        # Fully connected layers with residual connections
        self.fc1 = nn.Linear(hidden_size, hidden_size // 2)
        self.bn1 = nn.BatchNorm1d(hidden_size // 2)
        self.dropout1 = nn.Dropout(dropout_rate)
        
        self.fc2 = nn.Linear(hidden_size // 2, hidden_size // 4)
        self.bn2 = nn.BatchNorm1d(hidden_size // 4)
        self.dropout2 = nn.Dropout(dropout_rate)
        
        self.fc3 = nn.Linear(hidden_size // 4, output_size)

    def forward(self, x):
        # Input shape: (batch_size, seq_len, input_size)
        
        # LSTM output: (batch_size, seq_len, hidden_size)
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

class ResidualBlock(nn.Module):
    """Residual block for the MLP model"""
    def __init__(self, input_dim, dropout_rate=0.2):
        super(ResidualBlock, self).__init__()
        self.fc1 = nn.Linear(input_dim, input_dim)
        self.bn1 = nn.BatchNorm1d(input_dim)
        self.dropout1 = nn.Dropout(dropout_rate)
        
        self.fc2 = nn.Linear(input_dim, input_dim)
        self.bn2 = nn.BatchNorm1d(input_dim)
        self.dropout2 = nn.Dropout(dropout_rate)
    
    def forward(self, x):
        residual = x
        
        x = self.fc1(x)
        x = self.bn1(x)
        x = torch.relu(x)
        x = self.dropout1(x)
        
        x = self.fc2(x)
        x = self.bn2(x)
        
        x = x + residual  # Skip connection
        x = torch.relu(x)
        x = self.dropout2(x)
        
        return x

class MLPModel(nn.Module):
    """MLP model with residual connections for IV prediction"""
    def __init__(self, input_dim, hidden_dim, output_dim, dropout_rate=0.2):
        super(MLPModel, self).__init__()
        
        # Input layer
        self.input_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        # Residual blocks
        self.res_block1 = ResidualBlock(hidden_dim, dropout_rate)
        self.res_block2 = ResidualBlock(hidden_dim, dropout_rate)
        
        # Output layer
        self.output_layer = nn.Linear(hidden_dim, output_dim)
    
    def forward(self, x):
        x = self.input_layer(x)
        x = self.res_block1(x)
        x = self.res_block2(x)
        x = self.output_layer(x)
        return x

def prepare_sequence_data(data, target_col_index, n_steps):
    """
    Create sequences of data for time series prediction.
    
    Args:
        data: NumPy array of shape (n_samples, n_features)
        target_col_index: Index of the target column in the data array
        n_steps: Number of steps to look back
        
    Returns:
        X: Sequence data of shape (n_samples - n_steps, n_steps, n_features)
        y: Target values of shape (n_samples - n_steps,)
    """
    X, y = [], []
    for i in range(n_steps, len(data)):
        X.append(data[i-n_steps:i, :])
        y.append(data[i, target_col_index])
    return np.array(X), np.array(y)

def train_model(model, train_loader, val_loader, config, verbose=True):
    """
    Train the model with early stopping.
    
    Args:
        model: PyTorch model
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data
        config: Configuration object with training parameters
        verbose: Whether to print training progress
        
    Returns:
        model: Trained model
        train_losses: List of training losses
        val_losses: List of validation losses
    """
    model = model.to(config.device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    best_model_state = None
    patience_counter = 0
    
    for epoch in range(config.epochs):
        # Training phase
        model.train()
        train_loss = 0
        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(config.device)
            batch_y = batch_y.to(config.device)
            
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # Gradient clipping
            optimizer.step()
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        train_losses.append(train_loss)
        
        # Validation phase
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X = batch_X.to(config.device)
                batch_y = batch_y.to(config.device)
                
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        val_losses.append(val_loss)
        
        scheduler.step(val_loss)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1
        
        if verbose and (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{config.epochs}, Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
        
        # Early stopping
        if patience_counter >= config.early_stopping:
            if verbose:
                print(f"Early stopping after {epoch+1} epochs.")
            break
    
    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    return model, train_losses, val_losses

def find_optimal_steps(X, y, feature_columns, target_col, steps_list=[5, 10, 15, 20]):
    """
    Find the optimal number of steps for the LSTM model.
    
    Args:
        X: Feature data
        y: Target data
        feature_columns: List of feature column names
        target_col: Target column name
        steps_list: List of step values to try
        
    Returns:
        optimal_steps: Optimal number of steps
    """
    # Combine features and target for sequence creation
    combined_data = np.column_stack((X, y.reshape(-1, 1)))
    target_idx = X.shape[1]  # Target is the last column
    
    results = {}
    
    for n_steps in steps_list:
        print(f"\nTesting with {n_steps} steps...")
        
        # Create sequences
        X_seq, y_seq = prepare_sequence_data(combined_data, target_idx, n_steps)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X_seq, y_seq, test_size=0.3, random_state=42)
        
        # Convert to PyTorch tensors
        X_train_tensor = torch.FloatTensor(X_train)
        y_train_tensor = torch.FloatTensor(y_train).unsqueeze(1)
        X_test_tensor = torch.FloatTensor(X_test)
        y_test_tensor = torch.FloatTensor(y_test).unsqueeze(1)
        
        # Create data loaders
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
        train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
        
        # Initialize and train model
        model = LSTMModel(
            input_size=X_seq.shape[2],
            hidden_size=64,
            num_layers=1,
            output_size=1,
            dropout_rate=0.1
        )
        
        # Simple config for quick tests
        quick_config = Config()
        quick_config.epochs = 20
        quick_config.batch_size = 64
        quick_config.early_stopping = 5
        
        model, _, _ = train_model(
            model, train_loader, test_loader, 
            config=quick_config, verbose=False
        )
        
        # Evaluate
        model.eval()
        predictions = []
        actuals = []
        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                batch_X = batch_X.to(quick_config.device)
                batch_pred = model(batch_X).cpu().numpy()
                predictions.extend(batch_pred.flatten())
                actuals.extend(batch_y.numpy().flatten())
        
        mse = mean_squared_error(actuals, predictions)
        rmse = np.sqrt(mse)
        r2 = r2_score(actuals, predictions)
        
        results[n_steps] = {
            'mse': mse,
            'rmse': rmse,
            'r2': r2
        }
        
        print(f"Steps: {n_steps}, RMSE: {rmse:.6f}, R²: {r2:.6f}")
    
    # Find the best steps based on RMSE
    optimal_steps = min(results, key=lambda k: results[k]['rmse'])
    print(f"\nOptimal number of steps: {optimal_steps} with RMSE: {results[optimal_steps]['rmse']:.6f}")
    
    # Plot results
    plt.figure(figsize=(10, 6))
    plt.subplot(1, 2, 1)
    plt.plot([s for s in steps_list], [results[s]['rmse'] for s in steps_list], 'o-', label='RMSE')
    plt.title('RMSE vs Number of Steps')
    plt.xlabel('Number of Steps')
    plt.ylabel('RMSE')
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot([s for s in steps_list], [results[s]['r2'] for s in steps_list], 'o-', label='R²')
    plt.title('R² vs Number of Steps')
    plt.xlabel('Number of Steps')
    plt.ylabel('R²')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('optimal_steps.png')
    plt.close()
    
    return optimal_steps

def prepare_data_for_prediction(train_df, test_df, iv_columns):
    """
    Prepare data for prediction, including filling missing values and scaling.
    
    Args:
        train_df: Training dataframe
        test_df: Test dataframe
        iv_columns: List of implied volatility column names
        
    Returns:
        X_train: Scaled training features
        X_test: Scaled test features
        feature_cols: List of feature column names
        target_scalers: Dictionary of target scalers for each IV column
    """
    # Extract feature columns (X features and underlying)
    feature_cols = [col for col in train_df.columns if col.startswith("X")] + ["underlying"]
    print(f"Using {len(feature_cols)} base feature columns")
    
    # Feature engineering
    # Calculate mean and std of X features
    train_df['X_mean'] = train_df[[col for col in train_df.columns if col.startswith('X')]].mean(axis=1)
    train_df['X_std'] = train_df[[col for col in train_df.columns if col.startswith('X')]].std(axis=1)
    test_df['X_mean'] = test_df[[col for col in test_df.columns if col.startswith('X')]].mean(axis=1)
    test_df['X_std'] = test_df[[col for col in test_df.columns if col.startswith('X')]].std(axis=1)
    
    # Create ratio features for some X features
    for i in range(5):  # First 5 X features
        col = f'X{i}'
        if col in train_df.columns and 'underlying' in train_df.columns:
            train_df[f'{col}_ratio'] = train_df[col] / train_df['underlying']
            test_df[f'{col}_ratio'] = test_df[col] / test_df['underlying']
    
    # Update feature columns after feature engineering
    feature_cols = [col for col in train_df.columns 
                   if col.startswith('X') or col == 'underlying' or col.endswith('_ratio') 
                   or col in ['X_mean', 'X_std']]
    print(f"Using {len(feature_cols)} engineered feature columns")
    
    # Feature scaling
    feature_scaler = StandardScaler()
    X_train = feature_scaler.fit_transform(train_df[feature_cols])
    X_test = feature_scaler.transform(test_df[feature_cols])
    
    # Scale each target column separately
    target_scalers = {}
    for col in iv_columns:
        if col in train_df.columns:
            scaler = StandardScaler()
            train_df[f"{col}_scaled"] = scaler.fit_transform(train_df[col].values.reshape(-1, 1))
            target_scalers[col] = scaler
    
    return X_train, X_test, feature_cols, target_scalers

def main():
    """Main function to run the implied volatility prediction pipeline"""
    print("Starting implied volatility prediction with neural networks")
    start_time = time.time()
    
    # Load data
    print("Loading datasets...")
    train_df = pd.read_parquet('./train_data.parquet')
    test_df = pd.read_parquet('./test_data.parquet')
    sample_submission = pd.read_csv('./sample_submission.csv')
    
    print(f"Train shape: {train_df.shape}")
    print(f"Test shape: {test_df.shape}")
    print(f"Sample submission shape: {sample_submission.shape}")
    
    # Extract IV columns
    iv_columns = [col for col in train_df.columns if ('call_iv' in col or 'put_iv' in col)]
    print(f"Found {len(iv_columns)} IV columns")
    
    # Find columns with NaNs in test set (these are what we need to predict)
    iv_columns_with_nans = [col for col in iv_columns if col in test_df.columns and test_df[col].isna().any()]
    print(f"Need to predict {len(iv_columns_with_nans)} columns with NaNs")
    
    # Prepare data
    X_train, X_test, feature_cols, target_scalers = prepare_data_for_prediction(
        train_df, test_df, iv_columns
    )
    
    # Configuration
    config = Config()
    config.input_dim = len(feature_cols)
    
    # Find optimal number of steps if using LSTM
    # Since we're not working with time series data directly in this case,
    # we'll use the MLP model for this demonstration
    use_mlp = True
    
    # Train a separate model for each IV column with NaNs
    all_predictions = {}
    
    for target_col in iv_columns_with_nans:
        print(f"\n{'='*50}")
        print(f"Processing {target_col}")
        print(f"{'='*50}")
        
        # Skip if target column is not in training data
        if target_col not in train_df.columns:
            print(f"Warning: {target_col} not in training data, skipping")
            continue
        
        # Get non-NaN values for training
        valid_indices = ~train_df[target_col].isna()
        
        # Get the scaled target
        if use_mlp:
            y_train = train_df.loc[valid_indices, target_col].values
            
            # Scale the target
            target_scaler = StandardScaler()
            y_train_scaled = target_scaler.fit_transform(y_train.reshape(-1, 1)).flatten()
            
            # Split train/val/test
            X_train_filtered = X_train[valid_indices]
            
            X_train_split, X_val, y_train_split, y_val = train_test_split(
                X_train_filtered, y_train_scaled, 
                test_size=config.val_ratio/(config.train_ratio+config.val_ratio), 
                random_state=42
            )
            
            # Convert to PyTorch tensors
            X_train_tensor = torch.FloatTensor(X_train_split)
            y_train_tensor = torch.FloatTensor(y_train_split).unsqueeze(1)
            X_val_tensor = torch.FloatTensor(X_val)
            y_val_tensor = torch.FloatTensor(y_val).unsqueeze(1)
            X_test_tensor = torch.FloatTensor(X_test)
            
            # Create data loaders
            train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
            val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
            train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)
            
            # Initialize model
            model = MLPModel(
                input_dim=config.input_dim,
                hidden_dim=config.hidden_dim,
                output_dim=1,
                dropout_rate=config.dropout_rate
            )
            
        else:
            # This branch is for LSTM model if we decide to use it
            # We'd need to create sequences for time-series prediction
            pass
        
        # Train model
        print(f"Training model for {target_col}...")
        model, train_losses, val_losses = train_model(
            model, train_loader, val_loader, config, verbose=True
        )
        
        # Plot training history
        plt.figure(figsize=(10, 5))
        plt.plot(train_losses, label='Training Loss')
        plt.plot(val_losses, label='Validation Loss')
        plt.title(f'Training History for {target_col}')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        plt.savefig(f'{target_col}_training_history.png')
        plt.close()
        
        # Make predictions
        model.eval()
        with torch.no_grad():
            predictions = model(X_test_tensor.to(config.device)).cpu().numpy().flatten()
        
        # Inverse transform predictions
        predictions_unscaled = target_scaler.inverse_transform(predictions.reshape(-1, 1)).flatten()
        all_predictions[target_col] = predictions_unscaled
        
        # Calculate validation metrics
        print("Validation metrics:")
        with torch.no_grad():
            val_preds = model(X_val_tensor.to(config.device)).cpu().numpy().flatten()
        val_preds_unscaled = target_scaler.inverse_transform(val_preds.reshape(-1, 1)).flatten()
        y_val_unscaled = target_scaler.inverse_transform(y_val.reshape(-1, 1)).flatten()
        
        val_mse = mean_squared_error(y_val_unscaled, val_preds_unscaled)
        val_rmse = np.sqrt(val_mse)
        val_r2 = r2_score(y_val_unscaled, val_preds_unscaled)
        
        print(f"  RMSE: {val_rmse:.6f}")
        print(f"  R²: {val_r2:.6f}")
    
    # Prepare submission
    print("\nCreating submission file...")
    submission = pd.DataFrame()
    submission['timestamp'] = test_df['timestamp']
    
    # Add predicted values to submission
    for col in sample_submission.columns[1:]:
        if col in test_df.columns:
            submission[col] = test_df[col].copy()
            if col in all_predictions:
                nan_mask = test_df[col].isna()
                submission.loc[nan_mask, col] = all_predictions[col]
        else:
            # If column not in test_df, use default value
            print(f"Warning: Column {col} not found in test data. Using default value.")
            submission[col] = 0.2
    
    # Check for any remaining NaNs
    nan_cols = submission.columns[submission.isna().any()].tolist()
    if nan_cols:
        print(f"Warning: NaN values found in columns: {nan_cols}")
        for col in nan_cols:
            # Use mean of predictions for this column or default value
            if col in all_predictions:
                fill_value = np.nanmean(all_predictions[col])
            else:
                fill_value = 0.2
            submission[col] = submission[col].fillna(fill_value)
            print(f"Filled NaNs in {col} with {fill_value:.4f}")
    
    # Save submission
    submission.to_csv('nn_submission.csv', index=False)
    print(f"Submission file created with {len(submission)} rows and {len(submission.columns)} columns")
    
    # Report time taken
    end_time = time.time()
    print(f"\nTotal execution time: {end_time - start_time:.2f} seconds")

if __name__ == "__main__":
    main()
