import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import seaborn as sns
import matplotlib.pyplot as plt

st.set_page_config(page_title="Stock Prediction App", page_icon="📈", layout="wide")

# ------------------------------
# Sidebar: Inputs
# ------------------------------
st.sidebar.header("Controls")
ticker = st.sidebar.text_input("Stock ticker (e.g., AAPL, TCS.NS)", value="AAPL")
start_date = st.sidebar.date_input("Start date", value=datetime.today() - timedelta(days=5*365))
end_date = st.sidebar.date_input("End date", value=datetime.today())
test_size = st.sidebar.slider("Test size (last N days)", min_value=30, max_value=300, value=90, step=15)
forecast_horizon = st.sidebar.slider("Forecast horizon (days)", min_value=5, max_value=60, value=30, step=5)
feature_window = st.sidebar.slider("Rolling window (days)", min_value=5, max_value=60, value=20, step=5)
alpha = st.sidebar.slider("Ridge alpha (regularization)", min_value=0.1, max_value=10.0, value=1.0, step=0.1)
target_choice = st.sidebar.selectbox("Target to predict", ["Close", "Adj Close"])

st.sidebar.markdown("---")
st.sidebar.caption("Note: This app is for education. It uses a simple regression model and naive recursive forecasts.")

# ------------------------------
# Helper functions
# ------------------------------
@st.cache_data(show_spinner=True)
def fetch_data(ticker, start, end):
    df = yf.download(ticker, start=start, end=end, progress=False)
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.reset_index()
    return df

def engineer_features(df, target_col="Close", window=20):
    df = df.copy()
    # Basic returns
    df["Return_1d"] = df[target_col].pct_change()
    df["Return_5d"] = df[target_col].pct_change(5)

    # Rolling features
    df[f"MA_{window}"] = df[target_col].rolling(window).mean()
    df[f"STD_{window}"] = df[target_col].rolling(window).std()

    # Momentum/trend proxies
    df["High_Low_Spread"] = (df["High"] - df["Low"]) / df[target_col]
    df["Close_Open_Change"] = (df[target_col] - df["Open"]) / df["Open"]
    df["Volume_Change"] = df["Volume"].pct_change()

    # Lag target
    df[f"{target_col}_lag1"] = df[target_col].shift(1)
    df[f"{target_col}_lag5"] = df[target_col].shift(5)

    # Remove initial NaNs
    df = df.dropna().reset_index(drop=True)
    return df

def split_train_test(df, test_size_days):
    if len(df) <= test_size_days + 10:
        test_size_days = max(5, len(df)//5)
    train_df = df.iloc[:-test_size_days]
    test_df = df.iloc[-test_size_days:]
    return train_df, test_df

def train_model(train_df, feature_cols, target_col):
    X_train = train_df[feature_cols].values
    y_train = train_df[target_col].values
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=alpha, random_state=42))
    ])
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, test_df, feature_cols, target_col):
    X_test = test_df[feature_cols].values
    y_test = test_df[target_col].values
    y_pred = model.predict(X_test)
    return {
        "MAE": mean_absolute_error(y_test, y_pred),
        "RMSE": mean_squared_error(y_test, y_pred, squared=False),
        "R2": r2_score(y_test, y_pred),
        "y_test": y_test,
        "y_pred": y_pred
    }

def recursive_forecast(model, last_known_row, feature_cols, horizon, window, target_col, date_last):
    """
    Naive recursive forecast:
    - Uses last known features and predicted target to roll forward horizon days
    - Rolling stats updated with a simple online approach (approximation)
    """
    forecasts = []
    dates = []
    # Buffers for rolling calculations
    rolling_prices = list(last_known_row["rolling_prices"])
    rolling_returns = list(last_known_row["rolling_returns"])

    prev_close = last_known_row[target_col]

    for i in range(1, horizon+1):
        # Build synthetic feature row based on last known and prev prediction
        # Approximate next open/high/low as close; we're predicting close/adj close only.
        frow = {
            "Return_1d": (prev_close - last_known_row[target_col]) / last_known_row[target_col],
            "Return_5d": np.sum(rolling_returns[-5:]) if len(rolling_returns) >= 5 else 0.0,
            f"MA_{window}": np.mean(rolling_prices),
            f"STD_{window}": np.std(rolling_prices),
            "High_Low_Spread": 0.005,  # small spread assumption
            "Close_Open_Change": 0.0,  # assume open ≈ close
            "Volume_Change": 0.0,      # hold volume approx steady
            f"{target_col}_lag1": prev_close,
            f"{target_col}_lag5": rolling_prices[-5] if len(rolling_prices) >= 5 else prev_close
        }

        X = np.array([[frow[col] for col in feature_cols]])
        pred_close = model.predict(X)[0]
        forecasts.append(pred_close)

        # Update buffers
        rolling_prices.append(pred_close)
        if len(rolling_prices) > window:
            rolling_prices.pop(0)
        # Assume small daily return relative to previous
        rolling_returns.append((pred_close - prev_close) / (prev_close if prev_close != 0 else 1))
        if len(rolling_returns) > 5:
            rolling_returns.pop(0)

        prev_close = pred_close
        dates.append(date_last + pd.Timedelta(days=i))

    return pd.DataFrame({"Date": dates, "Predicted": forecasts})

# ------------------------------
# Main app
# ------------------------------
st.title("📈 Stock Market Prediction (Educational Demo)")
st.caption("Enter a ticker, choose dates, and explore a simple regression-based forecast.")

# Fetch data
data = fetch_data(ticker, start_date, end_date)
if data.empty:
    st.error("No data found. Check ticker or date range.")
    st.stop()

# Choose target column
if target_choice not in data.columns:
    st.warning(f"{target_choice} not available for this ticker. Falling back to Close.")
    target_choice = "Close"

# Engineer features
feat_df = engineer_features(data, target_col=target_choice, window=feature_window)

# Add buffers for forecasting
# Keep last 'window' prices and last 5 returns for the recursive forecast
last_window_prices = feat_df[target_choice].iloc[-feature_window:].tolist()
last_5_returns = feat_df["Return_1d"].iloc[-5:].tolist()
last_row = feat_df.iloc[-1].copy()
last_row["rolling_prices"] = last_window_prices
last_row["rolling_returns"] = last_5_returns

# Feature columns
feature_cols = [
    "Return_1d", "Return_5d",
    f"MA_{feature_window}", f"STD_{feature_window}",
    "High_Low_Spread", "Close_Open_Change", "Volume_Change",
    f"{target_choice}_lag1", f"{target_choice}_lag5"
]

# Train/test split
train_df, test_df = split_train_test(feat_df, test_size)

# Train model
model = train_model(train_df, feature_cols, target_choice)

# Evaluate
metrics = evaluate_model(model, test_df, feature_cols, target_choice)

# ------------------------------
# Layout: Charts and metrics
# ------------------------------
col1, col2, col3 = st.columns(3)
col1.metric("MAE", f"{metrics['MAE']:.2f}")
col2.metric("RMSE", f"{metrics['RMSE']:.2f}")
col3.metric("R²", f"{metrics['R2']:.3f}")

with st.expander("Model details"):
    st.write("Model: Ridge Regression with StandardScaler")
    st.write(f"Features: {feature_cols}")
    st.write(f"Train size: {len(train_df)} | Test size: {len(test_df)}")

# Price chart
st.subheader("Historical price")
fig1, ax1 = plt.subplots(figsize=(10, 4))
ax1.plot(data["Date"], data[target_choice], label=target_choice, color="#1f77b4")
ax1.set_xlabel("Date"); ax1.set_ylabel("Price")
ax1.legend(); ax1.grid(alpha=0.3)
st.pyplot(fig1)

# Predictions on test
st.subheader("Test predictions vs actual")
fig2, ax2 = plt.subplots(figsize=(10, 4))
ax2.plot(test_df["Date"], metrics["y_test"], label="Actual", color="#2ca02c")
ax2.plot(test_df["Date"], metrics["y_pred"], label="Predicted", color="#d62728")
ax2.set_xlabel("Date"); ax2.set_ylabel("Price")
ax2.legend(); ax2.grid(alpha=0.3)
st.pyplot(fig2)

# Forecast
st.subheader("Forecast (next days)")
forecast_df = recursive_forecast(
    model,
    last_row,
    feature_cols,
    forecast_horizon,
    feature_window,
    target_choice,
    feat_df["Date"].iloc[-1]
)

# Confidence-style bands (heuristic from RMSE)
band = metrics["RMSE"]
forecast_df["Lower"] = forecast_df["Predicted"] - 1.5 * band
forecast_df["Upper"] = forecast_df["Predicted"] + 1.5 * band

fig3, ax3 = plt.subplots(figsize=(10, 4))
# Show last 120 days of history for context
history_tail = data.iloc[-120:]
ax3.plot(history_tail["Date"], history_tail[target_choice], label="Recent actual", color="#1f77b4")
ax3.plot(forecast_df["Date"], forecast_df["Predicted"], label="Forecast", color="#d62728")
ax3.fill_between(forecast_df["Date"], forecast_df["Lower"], forecast_df["Upper"], color="#ff9896", alpha=0.2, label="Band")
ax3.set_xlabel("Date"); ax3.set_ylabel("Price")
ax3.legend(); ax3.grid(alpha=0.3)
st.pyplot(fig3)

# Feature heatmap
st.subheader("Feature correlations")
corr = feat_df[[target_choice] + feature_cols].corr()
fig4, ax4 = plt.subplots(figsize=(8, 6))
sns.heatmap(corr, annot=False, cmap="coolwarm", ax=ax4)
st.pyplot(fig4)

# Data preview
with st.expander("Data preview"):
    st.write(data.tail())
    st.write(feat_df.tail())

st.markdown("---")
st.caption("Educational tool only. Markets are unpredictable, and past data may not reflect future results.")