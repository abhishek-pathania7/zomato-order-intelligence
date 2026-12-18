"""Part A: clean the raw orders, check the result and write the audit table."""
import pandas as pd

from src.cleaning import clean_orders

raw = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])
log = []
orders = clean_orders(raw, log)

# Checks: the script stops with an error if any of these is false
cities = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}
distance = orders["distance_km"].dropna()
assert not orders.duplicated().any(), "duplicate rows remain"
assert set(orders["city"]) == cities, "unexpected city names"
assert (orders["items"] >= 1).all(), "items below 1"
assert (distance > 0).all(), "distance not positive"
assert orders["order_ts"].notna().all(), "unparsed dates"
assert orders["order_ts"].between("2026-01-01 00:00", "2026-04-30 23:59").all(), "date out of range"
assert pd.api.types.is_numeric_dtype(orders["order_value_inr"]), "order value not numeric"

lines = ["# Part A: data audit", "", "## Cleaning log", "",
         "| Step | Rows | Missing cells |", "|---|---|---|"]
lines += [f"| {step} | {rows} | {missing} |" for step, rows, missing in log]
with open("reports/partA_data_audit.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

for step, rows, missing in log:
    print(f"{step}: rows={rows}, missing={missing}")
print("All checks passed. Cleaned rows:", len(orders))
