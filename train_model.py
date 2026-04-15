import pandas as pd
import numpy as np
import joblib
import os

from sklearn.ensemble import RandomForestRegressor

os.makedirs("models", exist_ok=True)

df = pd.read_csv("data/retail_data.csv", parse_dates=["date"])

# Feature Engineering
df = df.sort_values("date")

for lag in [1, 7]:
    df[f"lag_{lag}"] = df["qty_sold"].shift(lag)

df["dayofweek"] = df["date"].dt.dayofweek

df = df.dropna()

features = ["lag_1", "lag_7", "dayofweek"]
X = df[features]
y = df["qty_sold"]

model = RandomForestRegressor(n_estimators=100)
model.fit(X, y)

joblib.dump({
    "model": model,
    "features": features
}, "models/forecast_model.pkl")

print("✅ Model trained and saved!")