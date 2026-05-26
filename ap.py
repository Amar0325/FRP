import pandas as pd
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# Ensure strict consistency for your project review
np.random.seed(42)
torch.manual_seed(42)

# =========================================================================
# DEEP LEARNING ARCHITECTURES (WITH REGULARIZATION DROPOUT)
# =========================================================================
class RNNModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, layer_type="LSTM", dropout_prob=0.2):
        super(RNNModel, self).__init__()
        self.layer_type = layer_type
        
        if layer_type == "LSTM":
            self.rnn = nn.LSTM(input_dim, hidden_dim, num_layers=2, batch_first=True, dropout=dropout_prob)
        else:
            self.rnn = nn.GRU(input_dim, hidden_dim, num_layers=2, batch_first=True, dropout=dropout_prob)
            
        self.fc1 = nn.Linear(hidden_dim, 16)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_prob)
        self.fc2 = nn.Linear(16, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # Forward pass through recurrent cells
        out, _ = self.rnn(x)
        # Gather output vector from the final lookback step
        out = self.fc1(out[:, -1, :])
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        return self.sigmoid(out)

# =========================================================================
# STEP 1: DEFINE CORE ENGINE PIPELINE
# =========================================================================
def run_stock_analysis(folder_name, file_name):
    file_path = os.path.join(folder_name, file_name)
    
    # 1. Load data
    df = pd.read_csv(file_path)
    data = df.copy()
    
    # Normalize headers
    data.columns = [c.strip() for c in data.columns]
    colmap = {c.lower(): c for c in data.columns}

    Open, High, Low, Close, Vol = colmap["open"], colmap["high"], colmap["low"], colmap["close"], colmap["volume"]

    # Date Chronology Handling
    for d in ["date", "timestamp", "datetime"]:
        if d in colmap:
            data[colmap[d]] = pd.to_datetime(data[colmap[d]])
            data = data.sort_values(colmap[d])
            break

    # 2. Structural Feature Engineering
    data["ret1"] = data[Close].pct_change()
    data["ma5"]  = data[Close].rolling(5).mean()
    data["ma10"] = data[Close].rolling(10).mean()
    data["vol5"] = data["ret1"].rolling(5).std()
    
    # RSI (Relative Strength Index)
    delta = data[Close].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-9)
    data["rsi14"] = 100 - (100 / (1 + rs))
    
    # MACD Trend Indicator
    exp1 = data[Close].ewm(span=12, adjust=False).mean()
    exp2 = data[Close].ewm(span=26, adjust=False).mean()
    data["macd"] = exp1 - exp2
    
    # ADVANCED FEATURES FOR VOLATILITY ASSETS (ATR)
    high_low = data[High] - data[Low]
    high_close = np.abs(data[High] - data[Close].shift())
    low_close = np.abs(data[Low] - data[Close].shift())
    ranges = pd.concat([high_low, high_close, low_close], axis=1)
    true_range = ranges.max(axis=1)
    data["atr14"] = true_range.rolling(14).mean()
    
    # Momentum Oscillator
    data["momentum"] = data[Close] - data[Close].shift(4)

    # 3. Horizon Target Mapping
    H = 5  
    margin = 0.002
    data["future_avg"] = data[Close].shift(-1).rolling(H).mean()
    data["Target"] = np.where(data["future_avg"] > data[Close] * (1 + margin), 1, 0)

    # Base Matrix Compilation
    features = [Open, High, Low, Close, Vol, "ma5", "ma10", "vol5", "rsi14", "macd", "atr14", "momentum"]
    
    # Save a copy of full data for future prediction before dropping NaNs
    full_data_for_future = data.copy()

    # Clean data for training/testing
    data = data.dropna().reset_index(drop=True)

    X_raw = data[features].values
    y_raw = data["Target"].values

    # =========================================================================
    # 4. CHRONOLOGICAL TRAIN-TEST SPLIT (SCALING)
    # =========================================================================
    split_idx = int(len(X_raw) * 0.8)

    # Fit scaling matrices ONLY using training parameters to isolate context
    scaler = StandardScaler()
    X_scaled = np.zeros_like(X_raw)
    X_scaled[:split_idx] = scaler.fit_transform(X_raw[:split_idx])
    X_scaled[split_idx:] = scaler.transform(X_raw[split_idx:])

    # =========================================================================
    # 5. SEPARATE PIPELINES: MACHINE LEARNING (2D) VS DEEP LEARNING (3D)
    # =========================================================================
    
    # --- PIPELINE A: Machine Learning Data (2D Tabular) ---
    X_train_ml = X_scaled[:split_idx]
    y_train_ml = y_raw[:split_idx]
    
    X_test_ml = X_scaled[split_idx:]
    y_test_ml = y_raw[split_idx:] 

    # --- PIPELINE B: Deep Learning Data (3D Sequences) ---
    lookback = 7  
    X_dl, y_dl = [], []
    
    for i in range(lookback - 1, len(X_scaled)):
        X_dl.append(X_scaled[i - lookback + 1 : i + 1])
        y_dl.append(y_raw[i]) 
        
    X_dl = np.array(X_dl)
    y_dl = np.array(y_dl)

    # Align DL split index 
    dl_split_idx = split_idx - (lookback - 1)
    
    X_train_dl = X_dl[:dl_split_idx]
    y_train_dl = y_dl[:dl_split_idx]
    
    X_test_dl = X_dl[dl_split_idx:]
    y_test_dl = y_dl[dl_split_idx:]

    # ==========================================
    # REGULARIZED MACHINE LEARNING MODULES
    # ==========================================
    print("Executing Regularized Logistic Regression...")
    lr = LogisticRegression(max_iter=10000, C=0.1, penalty='l2') 
    lr.fit(X_train_ml, y_train_ml)
    lr_preds = lr.predict(X_test_ml)

    print("Executing Structural Random Forest...")
    rf = RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=4, random_state=42) 
    rf.fit(X_train_ml, y_train_ml)
    rf_preds = rf.predict(X_test_ml)

    # ==========================================
    # ENHANCED DEEP LEARNING (LSTM & GRU)
    # ==========================================
    train_dataset = TensorDataset(torch.tensor(X_train_dl, dtype=torch.float32), torch.tensor(y_train_dl, dtype=torch.float32))
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True) 
    X_test_tensor = torch.tensor(X_test_dl, dtype=torch.float32)

    dl_predictions = {}
    trained_dl_models = {}
    epochs = 40  
    input_dim = len(features)
    hidden_dim = 64  

    for model_type in ["LSTM", "GRU"]:
        print(f"Training Regularized {model_type} Architecture...")
        model = RNNModel(input_dim, hidden_dim, layer_type=model_type, dropout_prob=0.3)
        criterion = nn.BCELoss()
        optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4) 
        
        model.train()
        for epoch in range(epochs):
            for batch_x, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_x).squeeze()
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
        
        model.eval()
        trained_dl_models[model_type] = model 
        with torch.no_grad():
            probs = model(X_test_tensor).squeeze().numpy()
            dl_predictions[model_type] = (probs >= 0.5).astype(int)

    lstm_preds = dl_predictions["LSTM"]
    gru_preds = dl_predictions["GRU"]

    # ==========================================
    # RESULTS, METRICS & CONFUSION MATRICES
    # ==========================================
    accuracies = {
        "Logistic Regression": accuracy_score(y_test_ml, lr_preds),
        "Random Forest": accuracy_score(y_test_ml, rf_preds),
        "LSTM": accuracy_score(y_test_ml, lstm_preds),
        "GRU": accuracy_score(y_test_ml, gru_preds)
    }

    best_model_name = max(accuracies, key=accuracies.get)

    print("\n" + "="*60)
    print(f" ACCURACY METRICS DASHBOARD: {file_name.upper()} ")
    print("="*60)
    
    def print_metrics(name, preds):
        acc = accuracies[name]
        prec = precision_score(y_test_ml, preds, zero_division=0)
        rec = recall_score(y_test_ml, preds, zero_division=0)
        f1 = f1_score(y_test_ml, preds, zero_division=0)
        cm = confusion_matrix(y_test_ml, preds)
        
        print(f"--- {name} ---")
        print(f"Accuracy:  {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall:    {rec:.4f}")
        print(f"F1 Score:  {f1:.4f}")
        print("Confusion Matrix:")
        print(f"True Negatives (Guessed Down, Was Down):  {cm[0][0]}")
        print(f"False Positives (Guessed Up, Was Down):   {cm[0][1]} <-- False Buy Signal")
        print(f"False Negatives (Guessed Down, Was Up):   {cm[1][0]} <-- Missed Opportunity")
        print(f"True Positives (Guessed Up, Was Up):      {cm[1][1]} <-- Successful Buy\n")

    print_metrics("Logistic Regression", lr_preds)
    print_metrics("Random Forest", rf_preds)
    print_metrics("LSTM", lstm_preds)
    print_metrics("GRU", gru_preds)

    print("*"*60)
    print(f" TROPHY WINNER: The best model is **{best_model_name}** with {accuracies[best_model_name]:.2%} accuracy.")
    print("*"*60)

    # ==========================================
    # LIVE / FUTURE PREDICTION (NON-VERIFIABLE)
    # ==========================================
    print("\n" + "="*60)
    print(" LIVE FUTURE TREND PREDICTION (Based on last available data)")
    print("="*60)
    
    # Grab the very last valid features from the original un-dropped dataframe
    live_data = full_data_for_future[features].dropna()
    latest_features_raw = live_data.tail(lookback).values
    
    # Scale the live data using the scaler we fit earlier
    latest_features_scaled = scaler.transform(latest_features_raw)
    
    # Prepare inputs for ML and DL
    X_live_ml = latest_features_scaled[-1].reshape(1, -1)
    X_live_dl = latest_features_scaled.reshape(1, lookback, len(features))
    X_live_tensor = torch.tensor(X_live_dl, dtype=torch.float32)

    # Make Predictions
    live_preds = {}
    live_preds["Logistic Regression"] = lr.predict(X_live_ml)[0]
    live_preds["Random Forest"] = rf.predict(X_live_ml)[0]
    
    with torch.no_grad():
        lstm_prob = trained_dl_models["LSTM"](X_live_tensor).item()
        gru_prob = trained_dl_models["GRU"](X_live_tensor).item()
        live_preds["LSTM"] = 1 if lstm_prob >= 0.5 else 0
        live_preds["GRU"] = 1 if gru_prob >= 0.5 else 0

    # Print Live Predictions
    for model_name, pred in live_preds.items():
        trend = "UP TREND" if pred == 1 else "DOWN / FLAT TREND"
        print(f"{model_name:<20} predicts: {trend}")

    print("\n(Note: These predictions project into future days not yet recorded in the CSV.)")

    # ==========================================
    # VISUALIZATION MAPPING
    # ==========================================
    test_idx = data.index[split_idx:]
    close_test = data.loc[test_idx, Close].values

    fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True)
    models_setup = [
        ("Logistic Regression", lr_preds, "royalblue", axes[0]),
        ("Random Forest", rf_preds, "darkorange", axes[1]),
        ("LSTM (Deep Learning)", lstm_preds, "purple", axes[2]),
        ("GRU (Deep Learning)", gru_preds, "teal", axes[3])
    ]

    for title, preds, color, ax in models_setup:
        ax.plot(close_test, label="Actual Price", color=color, alpha=0.5, linewidth=1.5)
        up_idx = np.where(preds == 1)[0]
        down_idx = np.where(preds == 0)[0]
        ax.scatter(up_idx, close_test[up_idx], marker="^", color="green", s=20, label="Predicted UP Trend", alpha=0.8)
        ax.scatter(down_idx, close_test[down_idx], marker="v", color="red", s=20, label="Predicted DOWN/FLAT", alpha=0.8)
        ax.set_title(f"{title} Trend Mapping")
        ax.legend(loc="upper left")
        ax.grid(True, alpha=0.2)

    plt.xlabel("Test Timeline Context Progress (Days)")
    plt.tight_layout()
    plt.show()

# =========================================================================
# STEP 2: USER INTERACTIVE FILE EXECUTION ROUTER
# =========================================================================
TARGET_TICKER = "BDCZ.csv" 

STOCKS_FOLDER = "stocks"
BITCOIN_FOLDER = "bitcoin"

if os.path.exists(os.path.join(STOCKS_FOLDER, TARGET_TICKER)):
    run_stock_analysis(folder_name=STOCKS_FOLDER, file_name=TARGET_TICKER)
elif os.path.exists(os.path.join(BITCOIN_FOLDER, TARGET_TICKER)):
    run_stock_analysis(folder_name=BITCOIN_FOLDER, file_name=TARGET_TICKER)
else:
    print(f"Error: Target pathing missing file '{TARGET_TICKER}' inside working assets workspace.")