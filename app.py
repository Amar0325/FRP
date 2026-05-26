import streamlit as st
import pandas as pd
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

# Ensure strict consistency
np.random.seed(42)
torch.manual_seed(42)

# ==========================================
# 1. DEEP LEARNING ARCHITECTURE
# ==========================================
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
        out, _ = self.rnn(x)
        out = self.fc1(out[:, -1, :])
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        return self.sigmoid(out)

# ==========================================
# 2. CORE ENGINE PIPELINE
# ==========================================
@st.cache_data # Cache data processing to speed up re-runs
def process_data(df):
    data = df.copy()
    data.columns = [c.strip() for c in data.columns]
    colmap = {c.lower(): c for c in data.columns}

    Open, High, Low, Close, Vol = colmap["open"], colmap["high"], colmap["low"], colmap["close"], colmap["volume"]

    for d in ["date", "timestamp", "datetime"]:
        if d in colmap:
            data[colmap[d]] = pd.to_datetime(data[colmap[d]])
            data = data.sort_values(colmap[d])
            break

    data["ret1"] = data[Close].pct_change()
    data["ma5"]  = data[Close].rolling(5).mean()
    data["ma10"] = data[Close].rolling(10).mean()
    data["vol5"] = data["ret1"].rolling(5).std()
    
    delta = data[Close].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-9)
    data["rsi14"] = 100 - (100 / (1 + rs))
    
    exp1 = data[Close].ewm(span=12, adjust=False).mean()
    exp2 = data[Close].ewm(span=26, adjust=False).mean()
    data["macd"] = exp1 - exp2
    
    high_low = data[High] - data[Low]
    high_close = np.abs(data[High] - data[Close].shift())
    low_close = np.abs(data[Low] - data[Close].shift())
    ranges = pd.concat([high_low, high_close, low_close], axis=1)
    true_range = ranges.max(axis=1)
    data["atr14"] = true_range.rolling(14).mean()
    
    data["momentum"] = data[Close] - data[Close].shift(4)

    H, margin = 5, 0.002
    data["future_avg"] = data[Close].shift(-1).rolling(H).mean()
    data["Target"] = np.where(data["future_avg"] > data[Close] * (1 + margin), 1, 0)

    features = [Open, High, Low, Close, Vol, "ma5", "ma10", "vol5", "rsi14", "macd", "atr14", "momentum"]
    full_data = data.copy()
    data = data.dropna().reset_index(drop=True)
    
    return data, full_data, features, Close

# ==========================================
# 3. STREAMLIT UI & EXECUTION
# ==========================================
st.set_page_config(page_title="Stock Trend Predictor", layout="wide")

st.title("📈 Stock & Crypto Trend Prediction Dashboard")
st.markdown(""" 
Upload a dataset (CSV) containing historical OHLCV data to train Machine Learning and Deep Learning models to predict market trends.
""")

# Sidebar Controls
st.sidebar.header("Dashboard Configuration")
uploaded_file = st.sidebar.file_uploader("Upload CSV Data (e.g., BDCZ.csv)", type=["csv"])

lookback = st.sidebar.slider("Sequence Lookback (Days)", min_value=3, max_value=14, value=7)
epochs = st.sidebar.slider("Deep Learning Epochs", min_value=10, max_value=100, value=40, step=10)

if uploaded_file is not None:
    # 1. Load and display data
    df = pd.read_csv(uploaded_file)
    st.subheader(f"Raw Data Preview: {uploaded_file.name}")
    st.dataframe(df.tail())
    
    data, full_data, features, Close_col = process_data(df)
    
    if st.button("🚀 Train Models & Analyze Trends"):
        with st.spinner("Training ML and Deep Learning Architectures... This may take a minute."):
            
            # --- Data Splitting and Scaling ---
            X_raw = data[features].values
            y_raw = data["Target"].values
            split_idx = int(len(X_raw) * 0.8)

            scaler = StandardScaler()
            X_scaled = np.zeros_like(X_raw)
            X_scaled[:split_idx] = scaler.fit_transform(X_raw[:split_idx])
            X_scaled[split_idx:] = scaler.transform(X_raw[split_idx:])

            # ML Data
            X_train_ml, y_train_ml = X_scaled[:split_idx], y_raw[:split_idx]
            X_test_ml, y_test_ml = X_scaled[split_idx:], y_raw[split_idx:] 

            # DL Data
            X_dl, y_dl = [], []
            for i in range(lookback - 1, len(X_scaled)):
                X_dl.append(X_scaled[i - lookback + 1 : i + 1])
                y_dl.append(y_raw[i]) 
                
            X_dl, y_dl = np.array(X_dl), np.array(y_dl)
            dl_split_idx = split_idx - (lookback - 1)
            
            X_train_dl, y_train_dl = X_dl[:dl_split_idx], y_dl[:dl_split_idx]
            X_test_dl, y_test_dl = X_dl[dl_split_idx:], y_dl[dl_split_idx:]

            # --- Train Models ---
            # Logistic Regression
            lr = LogisticRegression(max_iter=10000, C=0.1, penalty='l2') 
            lr.fit(X_train_ml, y_train_ml)
            lr_preds = lr.predict(X_test_ml)

            # Random Forest
            rf = RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=4, random_state=42) 
            rf.fit(X_train_ml, y_train_ml)
            rf_preds = rf.predict(X_test_ml)

            # PyTorch DL Models
            train_dataset = TensorDataset(torch.tensor(X_train_dl, dtype=torch.float32), torch.tensor(y_train_dl, dtype=torch.float32))
            train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True) 
            X_test_tensor = torch.tensor(X_test_dl, dtype=torch.float32)

            dl_predictions = {}
            trained_dl_models = {}
            input_dim = len(features)
            hidden_dim = 64  

            for model_type in ["LSTM", "GRU"]:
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

            # --- Metrics Dashboard ---
            st.markdown("---")
            st.header("📊 Model Evaluation Dashboard")
            
            def get_metrics(name, preds):
                return {
                    "Model": name,
                    "Accuracy": accuracy_score(y_test_ml, preds),
                    "Precision": precision_score(y_test_ml, preds, zero_division=0),
                    "Recall": recall_score(y_test_ml, preds, zero_division=0),
                    "F1 Score": f1_score(y_test_ml, preds, zero_division=0)
                }

            results = [
                get_metrics("Logistic Regression", lr_preds),
                get_metrics("Random Forest", rf_preds),
                get_metrics("LSTM", lstm_preds),
                get_metrics("GRU", gru_preds)
            ]
            
            results_df = pd.DataFrame(results).set_index("Model")
            st.dataframe(results_df.style.highlight_max(axis=0, color='lightgreen'))

            best_model_name = results_df['Accuracy'].idxmax()
            st.success(f"🏆 **Trophy Winner:** The best model is **{best_model_name}** with **{results_df.loc[best_model_name, 'Accuracy']:.2%}** accuracy.")

            # --- Visualizations ---
            st.markdown("---")
            st.header("📉 Test Data Trend Mapping")
            
            test_idx = data.index[split_idx:]
            close_test = data.loc[test_idx, Close_col].values

            fig, axes = plt.subplots(4, 1, figsize=(12, 16), sharex=True)
            models_setup = [
                ("Logistic Regression", lr_preds, "royalblue", axes[0]),
                ("Random Forest", rf_preds, "darkorange", axes[1]),
                ("LSTM", lstm_preds, "purple", axes[2]),
                ("GRU", gru_preds, "teal", axes[3])
            ]

            for title, preds, color, ax in models_setup:
                ax.plot(close_test, label="Actual Price", color=color, alpha=0.5, linewidth=1.5)
                up_idx = np.where(preds == 1)[0]
                down_idx = np.where(preds == 0)[0]
                ax.scatter(up_idx, close_test[up_idx], marker="^", color="green", s=30, label="Predicted UP Trend", alpha=0.8)
                ax.scatter(down_idx, close_test[down_idx], marker="v", color="red", s=30, label="Predicted DOWN/FLAT", alpha=0.8)
                ax.set_title(f"{title} Trend Mapping")
                ax.legend(loc="upper left")
                ax.grid(True, alpha=0.2)

            plt.xlabel("Test Timeline Context Progress (Days)")
            plt.tight_layout()
            st.pyplot(fig) # Display matplotlib figure in Streamlit

            # --- Live Future Prediction ---
            st.markdown("---")
            st.header("🔮 Live Future Trend Prediction")
            st.write("Predictions based on the last available data sequences.")

            live_data = full_data[features].dropna()
            latest_features_raw = live_data.tail(lookback).values
            latest_features_scaled = scaler.transform(latest_features_raw)
            
            X_live_ml = latest_features_scaled[-1].reshape(1, -1)
            X_live_dl = latest_features_scaled.reshape(1, lookback, len(features))
            X_live_tensor = torch.tensor(X_live_dl, dtype=torch.float32)

            live_preds = {
                "Logistic Regression": lr.predict(X_live_ml)[0],
                "Random Forest": rf.predict(X_live_ml)[0]
            }
            
            with torch.no_grad():
                lstm_prob = trained_dl_models["LSTM"](X_live_tensor).item()
                gru_prob = trained_dl_models["GRU"](X_live_tensor).item()
                live_preds["LSTM"] = 1 if lstm_prob >= 0.5 else 0
                live_preds["GRU"] = 1 if gru_prob >= 0.5 else 0

            cols = st.columns(4)
            for idx, (model_name, pred) in enumerate(live_preds.items()):
                trend = "UP TREND 🚀" if pred == 1 else "DOWN / FLAT TREND 🔻"
                color = "normal" if pred == 1 else "error"
                cols[idx].metric(label=model_name, value=trend)

else:
    st.info("👆 Please upload a CSV dataset from the sidebar to begin analysis.")