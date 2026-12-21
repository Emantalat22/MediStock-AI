"""
Checks that the synthetic data is logically consistent.

Run from the project folder:   python dataset/check_dataset.py
"""
import sys
from pathlib import Path
import pandas as pd

FOLDER = Path(__file__).parent
data = pd.read_csv(FOLDER / "pharmacy_data.csv", parse_dates=["date"])
batches = pd.read_csv(FOLDER / "batches.csv", parse_dates=["received_date", "mfg_date", "expiry_date"])
sales = pd.read_csv(FOLDER / "sales.csv", parse_dates=["sale_date"])

results = []


def check(name, passed):
    results.append(passed)
    print(("PASS " if passed else "FAIL ") + name)


# Today's stock = yesterday's stock + received - sold - expired
previous = data.groupby("medicine_id")["closing_stock"].shift(fill_value=0)
balance = previous + data["units_received"] - data["units_sold"] - data["units_expired"]
check("Daily stock balances", (balance == data["closing_stock"]).all())
check("No negative stock", (data["closing_stock"] >= 0).all())

sold = sales.groupby("batch_id")["quantity"].sum()
total = (batches["batch_id"].map(sold).fillna(0)
         + batches["quantity_expired"] + batches["quantity_remaining"])
check("Each batch: sold + expired + remaining = received",
      (total == batches["quantity_received"]).all())

joined = sales.merge(batches[["batch_id", "received_date", "expiry_date"]], on="batch_id")
check("Nothing sold on or after expiry", (joined["sale_date"] < joined["expiry_date"]).all())
check("Nothing sold before delivery", (joined["sale_date"] >= joined["received_date"]).all())
check("Manufactured before received", (batches["mfg_date"] < batches["received_date"]).all())

# Only batches whose expiry date has passed have a known outcome
finished = batches[batches["expiry_date"] <= data["date"].max()]
wasted = (finished["quantity_expired"] > 0)

print("\nSummary")
print(f"  Medicines:                     {data['medicine_id'].nunique()}")
print(f"  Days of history:               {data['date'].nunique()}")
print(f"  Batches:                       {len(batches)}")
print(f"  Batches with known outcome:    {len(finished)}")
print(f"  ...of which expired with stock: {wasted.sum()} ({wasted.mean():.1%})")
print(f"  Medicine-days with a stockout: {data['stockout'].mean():.1%}")
print(f"  Planted unusual days:          {(data['planted_anomaly'] != 'none').sum()}")

sys.exit(0 if all(results) else 1)
