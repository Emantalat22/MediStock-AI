"""Reads current data from MySQL and runs the saved models."""
from pathlib import Path
import joblib
import pandas as pd
from ml.features import *

MODELS = Path(__file__).parent.parent / "models"
models = {n: joblib.load(MODELS / f"{n}.pkl") for n in ["demand7", "demand30", "expiry", "stockout"]}
SAFETY_DAYS = 7


def level(p):
    return "High" if p > 0.65 else "Medium" if p >= 0.35 else "Low"


def analyse(query):
    meds = query("""SELECT m.*, s.lead_days, s.name AS supplier FROM medicines m
                    JOIN suppliers s USING (supplier_id) WHERE active=1""")
    batches = query("""SELECT b.*, m.name FROM batches b JOIN medicines m USING (medicine_id)
                       WHERE quantity > 0 AND active=1 ORDER BY expiry_date""")
    sales = query("SELECT sale_date, medicine_id, SUM(quantity) q FROM sales GROUP BY 1, 2")
    sales["sale_date"] = pd.to_datetime(sales.sale_date)
    today = sales.sale_date.max()          # "today" = last day in the data
    days = pd.date_range(end=today, periods=60)
    daily = (sales.pivot(index="sale_date", columns="medicine_id", values="q").astype(float)
             .reindex(index=days, columns=meds.medicine_id).fillna(0))
    now = demand_table(daily.rename_axis(columns="medicine_id"))
    now = now[now.date == today].set_index("medicine_id").loc[meds.medicine_id]
    for h in (7, 30):
        meds[f"forecast{h}"] = models[f"demand{h}"].predict(now[DEMAND]).clip(0).round()
    avg7, avg30 = daily.tail(7).mean(), daily.tail(30).mean()

    batches["days_left"] = (pd.to_datetime(batches.expiry_date) - today).dt.days
    batches["value"] = batches.quantity * batches.purchase_price.astype(float)
    ahead, rows = {}, []
    for b in batches.itertuples():          # already sorted by expiry (FEFO)
        m = b.medicine_id
        rows.append(expiry_row(b.days_left, b.quantity, ahead.get(m, 0), avg7[m], avg30[m]))
        if b.days_left > 0:
            ahead[m] = ahead.get(m, 0) + b.quantity
    batches["risk"] = models["expiry"].predict_proba(pd.DataFrame(rows)[EXPIRY])[:, 1] if rows else []
    batches["level"] = batches.risk.map(level)
    batches.loc[batches.days_left <= 0, "level"] = "Expired"      # date rule, not ML

    meds["stock"] = meds.medicine_id.map(ahead).fillna(0)
    rows = [stockout_row(m.stock, avg7[m.medicine_id], avg30[m.medicine_id], m.lead_days)
            for m in meds.itertuples()]
    meds["risk"] = models["stockout"].predict_proba(pd.DataFrame(rows)[STOCKOUT])[:, 1]
    meds["level"] = meds.risk.map(level)
    rate = meds.forecast30 / 30                                   # calculation from here on
    meds["cover"] = (meds.stock / rate.clip(lower=0.1)).round()
    need = rate * (meds.lead_days + 30 + SAFETY_DAYS) - meds.stock
    reorder = meds.stock <= rate * (meds.lead_days + SAFETY_DAYS)
    meds["order_qty"] = need.clip(lower=0).round().where(reorder | (meds.level == "High"), 0)
    meds["order_in"] = (meds.cover - meds.lead_days - SAFETY_DAYS).clip(lower=0).round()
    return today, meds, batches, daily
