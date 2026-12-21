"""
Creates SYNTHETIC pharmacy data by simulating one pharmacy day by day.
Nothing here is real patient, pharmacy or supplier data.

Run from the project folder:   python dataset/generate_data.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

OUTPUT = Path(__file__).parent
START, END = "2024-01-01", "2026-12-20"
rng = np.random.default_rng(42)          # fixed seed = same data every run

# category -> medicine names
CATALOGUE = {
    "Analgesic": ["Paracetamol 500mg", "Ibuprofen 400mg", "Diclofenac 50mg",
                  "Naproxen 500mg", "Mefenamic Acid 500mg", "Aspirin 300mg"],
    "Antibiotic": ["Amoxicillin 500mg", "Co-amoxiclav 625mg", "Azithromycin 500mg",
                   "Cefixime 400mg", "Ciprofloxacin 500mg", "Metronidazole 400mg"],
    "Antihistamine": ["Cetirizine 10mg", "Loratadine 10mg", "Fexofenadine 120mg",
                      "Chlorpheniramine 4mg", "Desloratadine 5mg", "Levocetirizine 5mg"],
    "Gastric": ["Omeprazole 20mg", "Esomeprazole 40mg", "Famotidine 20mg",
                "Domperidone 10mg", "Antacid Suspension", "Lactulose Syrup"],
    "Antidiabetic": ["Metformin 500mg", "Glimepiride 2mg", "Gliclazide 80mg",
                     "Sitagliptin 50mg", "Empagliflozin 10mg", "Pioglitazone 30mg"],
    "Cardiac": ["Amlodipine 5mg", "Losartan 50mg", "Atenolol 50mg",
                "Atorvastatin 20mg", "Clopidogrel 75mg", "Bisoprolol 5mg"],
    "Respiratory": ["Salbutamol Inhaler", "Montelukast 10mg", "Cough Syrup",
                    "Beclometasone Inhaler", "Theophylline 200mg", "Ambroxol Syrup"],
    "Vitamin": ["Vitamin C 500mg", "Vitamin D3 Capsule", "Calcium Tablet",
                "Folic Acid 5mg", "Iron Supplement", "Multivitamin"],
    "Rehydration": ["ORS Sachet", "Zinc Syrup", "Glucose Powder",
                    "Electrolyte Drink", "Loperamide 2mg", "Probiotic Sachet"],
    "Dermatology": ["Clotrimazole Cream", "Hydrocortisone Cream", "Fusidic Acid Cream",
                    "Calamine Lotion", "Permethrin Lotion", "Mupirocin Ointment"],
}

# category -> (month of highest demand, strength of the seasonal swing)
SEASONS = {
    "Respiratory": (1, 0.6), "Antibiotic": (1, 0.3), "Antihistamine": (3, 0.5),
    "Rehydration": (7, 0.7), "Dermatology": (8, 0.3), "Gastric": (6, 0.2),
}


def make_suppliers():
    names = ["Alpha Pharma Distributors", "CareLine Medical Supply", "Delta Health Traders",
             "Evergreen Pharma", "Prime Meds Wholesale", "Unity Drug Agency"]
    return pd.DataFrame([
        {"supplier_id": i, "name": name, "phone": f"000-000000{i}",
         "email": f"orders@supplier{i}.example", "address": f"Sample address {i}"}
        for i, name in enumerate(names, start=1)
    ])


def make_medicines():
    rows = []
    for category, names in CATALOGUE.items():
        for name in names:
            price = round(float(rng.uniform(5, 120)), 2)   # PKR per unit, illustrative
            rows.append({"medicine_id": len(rows) + 1, "name": name,
                         "category": category, "unit": "unit",
                         "purchase_price": price,
                         "selling_price": round(price * 1.25, 2),
                         "supplier_id": int(rng.integers(1, 7))})
    return pd.DataFrame(rows)


def expected_demand(day, category, base, yearly_trend):
    """Average demand for one day: base level x season x trend x weekday."""
    peak, strength = SEASONS.get(category, (1, 0.05))
    season = 1 + strength * np.cos(2 * np.pi * (day.month - peak) / 12)
    trend = max(0.3, 1 + yearly_trend * (day - pd.Timestamp(START)).days / 365)
    weekday = 0.75 if day.dayofweek == 6 else 1.0          # quieter on Sundays
    return base * season * trend * weekday


def simulate():
    medicines, suppliers = make_medicines(), make_suppliers()
    # Hidden supplier behaviour: (usual lead time in days, chance of a delay)
    behaviour = {1: (3, 0.05), 2: (4, 0.10), 3: (5, 0.30),
                 4: (6, 0.10), 5: (7, 0.15), 6: (10, 0.35)}
    daily, sales, batches, purchases = [], [], [], []
    days = pd.date_range(START, END)

    for med in medicines.itertuples():
        speed = rng.choice(["fast", "medium", "slow"], p=[0.25, 0.40, 0.35])
        low, high = {"fast": (8, 25), "medium": (2, 8), "slow": (0.2, 1.5)}[speed]
        base = rng.uniform(low, high)
        yearly_trend = rng.uniform(-0.2, 0.25)
        lead, delay_chance = behaviour[med.supplier_id]

        stock = []          # batches that still have units
        pending = []        # orders that have not arrived yet
        recent = [base]     # demand seen lately, used to decide order sizes

        for n, day in enumerate(days):
            average = float(np.mean(recent[-30:]))
            on_shelf = sum(b["quantity_remaining"] for b in stock)

            # 1. Place an order when stock is low (the owner sometimes forgets)
            low_stock = on_shelf <= average * (lead + 1.5)
            if n == 0 or (low_stock and not pending and rng.random() > 0.45):
                quantity = average * rng.uniform(15, 75)
                if rng.random() < 0.25:                    # over-ordering mistake
                    quantity *= rng.uniform(4, 10)
                delay = int(rng.integers(2, 9)) if rng.random() < delay_chance else 0
                wait = 0 if n == 0 else lead + delay
                order = {"purchase_id": len(purchases) + 1,
                         "supplier_id": med.supplier_id,
                         "medicine_id": med.medicine_id, "batch_id": None,
                         "quantity": max(10, int(round(quantity, -1))),
                         "order_date": day,
                         "expected_date": day + pd.Timedelta(days=0 if n == 0 else lead),
                         "received_date": None,
                         "arrives": day + pd.Timedelta(days=wait)}
                purchases.append(order)
                pending.append(order)

            # 2. Receive deliveries: each one becomes a new batch
            received = 0
            for order in [o for o in pending if o["arrives"] <= day]:
                age = int(rng.integers(30, 180))
                if rng.random() < 0.35:                    # short-dated delivery
                    days_left = int(rng.integers(45, 180))
                else:
                    days_left = int(rng.integers(270, 900))
                batch = {"batch_id": len(batches) + 1, "medicine_id": med.medicine_id,
                         "batch_number": f"B{med.medicine_id:02d}-{len(batches) + 1:05d}",
                         "received_date": day,
                         "mfg_date": day - pd.Timedelta(days=age),
                         "expiry_date": day + pd.Timedelta(days=days_left),
                         "quantity_received": order["quantity"],
                         "purchase_price": med.purchase_price,
                         "quantity_remaining": order["quantity"],
                         "quantity_expired": 0}
                batches.append(batch)
                stock.append(batch)
                order["batch_id"], order["received_date"] = batch["batch_id"], day
                received += order["quantity"]
                pending.remove(order)

            # 3. Write off stock that has reached its expiry date
            expired = 0
            for batch in stock:
                if batch["expiry_date"] <= day:
                    expired += batch["quantity_remaining"]
                    batch["quantity_expired"] = batch["quantity_remaining"]
                    batch["quantity_remaining"] = 0

            # 4. Today's customer demand, with a few planted unusual days
            mean = expected_demand(day, med.category, base, yearly_trend)
            anomaly = "none"
            if base > 2 and rng.random() < 0.006:
                anomaly = "spike" if rng.random() < 0.6 else "drop"
                mean *= rng.uniform(3, 5) if anomaly == "spike" else 0.05
            demand = int(rng.poisson(mean))
            recent.append(demand)

            # 5. Sell using FEFO: first expiry, first out
            left = demand
            for batch in sorted(stock, key=lambda b: b["expiry_date"]):
                take = min(left, batch["quantity_remaining"])
                if take > 0:
                    batch["quantity_remaining"] -= take
                    left -= take
                    sales.append({"sale_date": day, "medicine_id": med.medicine_id,
                                  "batch_id": batch["batch_id"], "quantity": take,
                                  "unit_price": med.selling_price})
            stock = [b for b in stock if b["quantity_remaining"] > 0]

            daily.append({"date": day, "medicine_id": med.medicine_id,
                          "units_received": received, "units_sold": demand - left,
                          "units_expired": expired,
                          "closing_stock": sum(b["quantity_remaining"] for b in stock),
                          "stockout": int(left > 0), "planted_anomaly": anomaly})

    purchase_table = pd.DataFrame(purchases).drop(columns="arrives")
    purchase_table["batch_id"] = purchase_table["batch_id"].astype("Int64")
    return {"medicines": medicines, "suppliers": suppliers,
            "batches": pd.DataFrame(batches), "purchases": purchase_table,
            "sales": pd.DataFrame(sales), "pharmacy_data": pd.DataFrame(daily)}


if __name__ == "__main__":
    for name, table in simulate().items():
        table.to_csv(OUTPUT / f"{name}.csv", index=False, date_format="%Y-%m-%d")
        print(f"{name + '.csv':20s} {len(table):>7,} rows")
