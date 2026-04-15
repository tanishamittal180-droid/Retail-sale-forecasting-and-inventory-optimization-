import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os
from scipy.stats import norm

st.set_page_config(layout="wide")
st.title("📊 Retail Forecast & Inventory System")

# -----------------------------
# AUTO DATA LOAD (NO ERROR)
# -----------------------------
def load_data():
    if not os.path.exists("data/retail_data.csv"):
        st.warning("⚠️ Data not found. Generating automatically...")

        data = {
            "date": pd.date_range(start="2024-01-01", periods=100),
            "store_id": ["S1"] * 100,
            "item_id": ["I1"] * 100,
            "qty_sold": np.random.randint(10, 50, 100)
        }
        df = pd.DataFrame(data)
    else:
        df = pd.read_csv("data/retail_data.csv")

    df.columns = df.columns.str.lower().str.strip()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    df = df.dropna()

    return df

df = load_data()

# -----------------------------
# FILTERS
# -----------------------------
store = st.sidebar.selectbox("Store", df["store_id"].unique())
item = st.sidebar.selectbox("Item", df["item_id"].unique())

df = df[(df["store_id"] == store) & (df["item_id"] == item)]

# -----------------------------
# SALES TREND
# -----------------------------
st.subheader("📈 Sales Trend")

fig, ax = plt.subplots()
ax.plot(df["date"], df["qty_sold"])
st.pyplot(fig)

# -----------------------------
# FEATURE ENGINEERING
# -----------------------------
def create_features(df):
    df = df.sort_values("date")

    df["lag_1"] = df["qty_sold"].shift(1)
    df["lag_7"] = df["qty_sold"].shift(7)
    df["dayofweek"] = df["date"].dt.dayofweek

    return df

# -----------------------------
# FORECAST
# -----------------------------
st.subheader("🔮 Forecast")

horizon = st.slider("Days", 7, 30, 14)

forecast = []

if os.path.exists("models/forecast_model.pkl"):

    model_data = joblib.load("models/forecast_model.pkl")
    model = model_data["model"]
    features = model_data["features"]

    temp = create_features(df.copy()).dropna()

    last = temp.iloc[-1:].copy()

    for _ in range(horizon):
        pred = model.predict(last[features])[0]
        pred = max(0, pred)

        forecast.append(pred)

        new_row = last.copy()
        new_row["qty_sold"] = pred
        new_row["date"] += pd.Timedelta(days=1)

        last = pd.concat([last, new_row]).iloc[-1:]
        last = create_features(last)

else:
    avg = df["qty_sold"].mean()
    forecast = [avg] * horizon

# -----------------------------
# PLOT FORECAST
# -----------------------------
future_dates = pd.date_range(df["date"].max(), periods=horizon+1)[1:]

fig2, ax2 = plt.subplots()
ax2.plot(df["date"], df["qty_sold"], label="Actual")
ax2.plot(future_dates, forecast, label="Forecast")
ax2.legend()

st.pyplot(fig2)

# -----------------------------
# INVENTORY
# -----------------------------
st.subheader("📦 Inventory")

on_hand = st.number_input("Stock", value=100)
lead_time = st.number_input("Lead Time", value=7)
service = st.slider("Service Level", 0.8, 0.99, 0.95)

std = np.std(df["qty_sold"])

z = norm.ppf(service)

demand = sum(forecast[:lead_time])
sigma = std * np.sqrt(lead_time)

ss = z * sigma
rop = demand + ss

annual = np.sum(forecast) * (365 / len(forecast))

holding = 100 * 0.2
eoq = np.sqrt((2 * annual * 500) / holding)

order_qty = max(0, max(eoq, rop - on_hand))

# -----------------------------
# OUTPUT
# -----------------------------
st.write("### Results")

col1, col2, col3 = st.columns(3)

col1.metric("Safety Stock", round(ss, 2))
col2.metric("Reorder Point", round(rop, 2))
col3.metric("EOQ", round(eoq, 2))

st.success(f"Order Quantity: {int(order_qty)} units")