import pandas as pd
import numpy as np
import os

# Create folder
os.makedirs("data", exist_ok=True)

np.random.seed(42)

dates = pd.date_range(start="2023-01-01", periods=200)

stores = ["S1", "S2"]
items = ["I1", "I2", "I3"]

data = []

for store in stores:
    for item in items:
        base = np.random.randint(20, 50)

        for date in dates:
            seasonality = 10 * np.sin(date.dayofyear / 365 * 2 * np.pi)
            noise = np.random.randint(-5, 5)

            qty = max(0, int(base + seasonality + noise))

            data.append([date, store, item, qty])

df = pd.DataFrame(data, columns=["date", "store_id", "item_id", "qty_sold"])

df.to_csv("data/retail_data.csv", index=False)

print("✅ Data generated successfully!")