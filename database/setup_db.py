"""Creates the MySQL database and loads the CSV data. WARNING: resets the database."""
import sys
from pathlib import Path
import pandas as pd
import pymysql
from werkzeug.security import generate_password_hash

ROOT = Path(__file__).parent.parent
sys.path.append(str(ROOT))
from config import DB, DB_NAME

read = lambda name: pd.read_csv(ROOT / "dataset" / f"{name}.csv")
con = pymysql.connect(**DB)
cur = con.cursor()
for statement in (ROOT / "database" / "schema.sql").read_text().split(";"):
    if statement.strip():
        cur.execute(statement)


def insert(table, frame):
    marks = ",".join(["%s"] * len(frame.columns))
    rows = frame.astype(object).where(frame.notna(), None).values.tolist()
    cur.executemany(f"INSERT INTO {table} ({','.join(frame.columns)}) VALUES ({marks})", rows)


suppliers, p = read("suppliers"), read("purchases")
got = p[p.received_date.notna() & (p.received_date < "2026-01-01")]
days = (pd.to_datetime(got.received_date) - pd.to_datetime(got.order_date)).dt.days
suppliers["lead_days"] = suppliers.supplier_id.map(days.groupby(got.supplier_id).mean())
insert("suppliers", suppliers)
insert("medicines", read("medicines").drop(columns=["unit", "purchase_price"]))
b = read("batches")
insert("batches", b[["batch_id", "medicine_id", "batch_number", "mfg_date", "expiry_date",
                     "purchase_price"]].assign(quantity=b.quantity_remaining + b.quantity_expired))
insert("sales", read("sales"))
cur.execute("INSERT INTO users (username, password_hash) VALUES (%s, %s)",
            ("admin", generate_password_hash("admin123")))
con.commit()
print("Database ready. Login: admin / admin123")
