"""Train, compare and save the models.   Run:  python ml/train.py"""
import sys
from pathlib import Path
import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import BaggingClassifier, BaggingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             precision_score, r2_score, recall_score, root_mean_squared_error)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

ROOT = Path(__file__).parent.parent
sys.path.append(str(ROOT))
from ml.features import *

VALID, TEST = pd.Timestamp("2025-07-01"), pd.Timestamp("2026-01-01")


def read(name, dates):
    return pd.read_csv(ROOT / "dataset" / f"{name}.csv", parse_dates=dates)


data = read("pharmacy_data", ["date"])
batches = read("batches", ["received_date", "expiry_date"])
sales = read("sales", ["sale_date"])
medicines = read("medicines", [])
purchases = read("purchases", ["order_date", "received_date"])
daily = data.pivot(index="date", columns="medicine_id", values="units_sold")
stock = data.pivot(index="date", columns="medicine_id", values="closing_stock")
out = data.pivot(index="date", columns="medicine_id", values="stockout")
avg7, avg30 = daily.rolling(7).mean(), daily.rolling(30).mean()
report = []


# ---------- Demand (regression) ----------
for horizon in (7, 30):
    table = demand_table(daily)
    future = daily.rolling(horizon).sum().shift(-horizon)
    # training windows containing a stockout are dropped: sales understate demand there
    short = out.rolling(horizon).max().shift(-horizon)
    keys = pd.MultiIndex.from_frame(table[["date", "medicine_id"]])
    table["target"] = future.stack(future_stack=True).reindex(keys).values
    table["short"] = short.stack(future_stack=True).reindex(keys).values
    table = table.dropna()
    table = table[table["short"] == 0]
    end = table["date"] + pd.Timedelta(days=horizon)
    train, valid = table[end < VALID], table[(table["date"] >= VALID) & (end < TEST)]
    full, test = table[end < TEST], table[table["date"] >= TEST]
    models = {
        "Linear Regression": LinearRegression(),
        "Bagging": BaggingRegressor(DecisionTreeRegressor(max_depth=8), n_estimators=30, random_state=1),
        "ANN": make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=300,
                             early_stopping=True, random_state=1)),
    }
    scores = {name: mean_absolute_error(valid["target"], m.fit(train[DEMAND], train["target"])
              .predict(valid[DEMAND])) for name, m in models.items()}
    best = min(scores, key=scores.get)          # chosen on validation, not on test
    for name, model in models.items():
        p = model.fit(full[DEMAND], full["target"]).predict(test[DEMAND])
        report.append(dict(task=f"demand{horizon}", model=name, chosen=name == best,
                           MAE=mean_absolute_error(test["target"], p),
                           RMSE=root_mean_squared_error(test["target"], p),
                           R2=r2_score(test["target"], p)))
    base = test["last30"] * horizon / 30
    report.append(dict(task=f"demand{horizon}", model="Baseline (moving average)", chosen=False,
                       MAE=mean_absolute_error(test["target"], base),
                       RMSE=root_mean_squared_error(test["target"], base),
                       R2=r2_score(test["target"], base)))
    joblib.dump(models[best], ROOT / "models" / f"demand{horizon}.pkl")


# ---------- Classification helper ----------
def classify(task, table, features):
    """table needs: date, known (date the outcome became known), target."""
    train, valid = table[table.known < VALID], table[(table.date >= VALID) & (table.known < TEST)]
    full, test = table[table.known < TEST], table[table.date >= TEST]
    tree = DecisionTreeClassifier(max_depth=6, min_samples_leaf=10, random_state=1)
    models = {
        "Decision Tree": tree,
        "Bagging": BaggingClassifier(tree, n_estimators=50, random_state=1),
        "SVM": CalibratedClassifierCV(make_pipeline(StandardScaler(), SVC()), cv=3),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(15)),
        "Naive Bayes": make_pipeline(StandardScaler(), GaussianNB()),
    }
    scores = {name: f1_score(valid.target, m.fit(train[features], train.target)
              .predict(valid[features])) for name, m in models.items()}
    best = max(scores, key=scores.get)
    for name, model in models.items():
        p = model.fit(full[features], full.target).predict(test[features])
        report.append(dict(task=task, model=name, chosen=name == best,
                           accuracy=accuracy_score(test.target, p),
                           precision=precision_score(test.target, p, zero_division=0),
                           recall=recall_score(test.target, p), F1=f1_score(test.target, p),
                           confusion=confusion_matrix(test.target, p).tolist()))
    joblib.dump(models[best], ROOT / "models" / f"{task}.pkl")


# ---------- Expiry: will this batch still have units on its expiry date? ----------
sold = {i: g.groupby("sale_date").quantity.sum() for i, g in sales.groupby("batch_id")}
left = {}
for b in batches.itertuples():
    days = pd.date_range(b.received_date, daily.index.max())
    used = sold.get(b.batch_id, pd.Series(dtype=float)).reindex(days, fill_value=0).cumsum()
    left[b.batch_id] = (b.quantity_received - used).where(days < b.expiry_date, 0)
rows = []
for b in batches.itertuples():
    if b.quantity_expired > 0:
        known, target = b.expiry_date, 1
    elif b.quantity_remaining == 0:
        known, target = sold[b.batch_id].index.max(), 0
    else:
        continue                                    # outcome not known yet
    same = batches[(batches.medicine_id == b.medicine_id) & (batches.expiry_date < b.expiry_date)]
    for date in left[b.batch_id].index[::7]:
        quantity, m = left[b.batch_id][date], b.medicine_id
        if quantity <= 0 or date < daily.index[30]:
            continue
        ahead = sum(left[i].get(date, 0) for i in same.batch_id)
        row = expiry_row((b.expiry_date - date).days, quantity, ahead, avg7.at[date, m], avg30.at[date, m])
        rows.append(dict(row, date=date, known=known, target=target))
classify("expiry", pd.DataFrame(rows), EXPIRY)

# ---------- Stockout: will stock run out within lead time + 7 days? ----------
got = purchases[purchases.received_date < TEST]
lead = (got.received_date - got.order_date).dt.days.groupby(got.supplier_id).mean()
rows = []
for med in medicines.itertuples():
    m, days = med.medicine_id, lead[med.supplier_id]
    window = int(round(days)) + 7
    for i in range(30, len(daily) - window, 7):
        date = daily.index[i]
        row = stockout_row(stock.at[date, m], avg7.at[date, m], avg30.at[date, m], days)
        rows.append(dict(row, date=date, known=daily.index[i + window],
                         target=int(out[m].iloc[i + 1:i + window + 1].max())))
classify("stockout", pd.DataFrame(rows), STOCKOUT)

table = pd.DataFrame(report)
table.to_csv(ROOT / "models" / "comparison.csv", index=False)
for task, group in table.groupby("task", sort=False):
    print(f"\n== {task} ==\n" + group.dropna(axis=1, how="all").drop(columns="task").round(3).to_string(index=False))
