import secrets
import pandas as pd
import pymysql
from flask import Flask, abort, flash, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash
from config import DB, DB_NAME
from app.ml_predictions import analyse

app = Flask(__name__, template_folder="app/templates")
app.secret_key = secrets.token_hex(16)


def query(sql, args=()):
    con = pymysql.connect(database=DB_NAME, cursorclass=pymysql.cursors.DictCursor, **DB)
    with con, con.cursor() as cur:
        cur.execute(sql, args)
        columns = [c[0] for c in cur.description or []]
        rows = cur.fetchall()
        con.commit()
    return pd.DataFrame(rows, columns=columns)


@app.before_request
def guard():
    session.setdefault("token", secrets.token_hex(16))
    if request.method == "POST" and request.form.get("token") != session["token"]:
        abort(400)
    if request.endpoint != "login" and "user" not in session:
        return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        user = query("SELECT * FROM users WHERE username=%s", [request.form["username"]])
        if len(user) and check_password_hash(user.password_hash[0], request.form["password"]):
            session["user"] = user.username[0]
            return redirect("/")
        flash("Wrong username or password")
    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect("/login")


@app.route("/")
def dashboard():
    today, meds, batches, daily = analyse(query)
    risky = batches[batches.level.isin(["High", "Expired"])]
    cards = {"Medicines": len(meds), "Units in stock": f"{meds.stock.sum():,.0f}",
             "Inventory value (PKR)": f"{batches[batches.days_left > 0].value.sum():,.0f}",
             "Expiring within 90 days": int(batches.days_left.between(1, 90).sum()),
             "High stockout risk": int((meds.level == "High").sum()),
             "Value expired or high risk (PKR)": f"{risky.value.sum():,.0f}"}
    total = daily.sum(axis=1)
    return render_template("dashboard.html", cards=cards, today=today.date(),
                           labels=[d.strftime("%d %b") for d in total.index], values=total.tolist(),
                           top=meds.nlargest(8, "forecast30").to_dict("records"))


@app.route("/inventory")
def inventory():
    _, meds, batches, _ = analyse(query)
    q = request.args.get("q", "")
    if q:
        meds = meds[(meds.name + " " + meds.category).str.contains(q, case=False, regex=False)]
    return render_template("inventory.html", meds=meds.to_dict("records"), q=q,
                           batches=batches.to_dict("records"),
                           suppliers=query("SELECT * FROM suppliers").to_dict("records"))


@app.post("/medicine")
def save_medicine():
    f = request.form
    values = [f["name"].strip(), f["category"].strip(), float(f["price"]), int(f["supplier"])]
    if not values[0] or values[2] <= 0:
        flash("Enter a name and a positive price")
    elif f.get("id"):
        query("UPDATE medicines SET name=%s, category=%s, selling_price=%s, supplier_id=%s "
              "WHERE medicine_id=%s", values + [f["id"]])
        flash("Medicine updated")
    else:
        query("INSERT INTO medicines (name, category, selling_price, supplier_id) VALUES (%s,%s,%s,%s)", values)
        flash("Medicine added")
    return redirect("/inventory")


@app.post("/delete/<int:mid>")
def delete(mid):
    query("UPDATE medicines SET active=0 WHERE medicine_id=%s", [mid])   # keeps sales history
    flash("Medicine removed")
    return redirect("/inventory")


@app.post("/batch")
def add_batch():
    f = request.form
    if int(f["quantity"]) <= 0 or float(f["price"]) <= 0 or f["expiry"] <= f["mfg"]:
        flash("Check quantity, price and dates")
    else:
        query("INSERT INTO batches (medicine_id, batch_number, mfg_date, expiry_date, quantity, purchase_price) "
              "VALUES (%s,%s,%s,%s,%s,%s)",
              [f[k] for k in ["medicine", "number", "mfg", "expiry", "quantity", "price"]])
        flash("Batch added")
    return redirect("/inventory")


@app.post("/sell")
def sell():
    today, meds, batches, _ = analyse(query)
    mid, wanted = int(request.form["medicine"]), int(request.form["quantity"])
    med = meds[meds.medicine_id == mid]
    if med.empty or not 0 < wanted <= med.stock.iloc[0]:
        flash("Not enough unexpired stock, or invalid quantity")
        return redirect("/inventory")
    con = pymysql.connect(database=DB_NAME, **DB)
    with con, con.cursor() as cur:          # one transaction, earliest expiry first
        for b in batches[(batches.medicine_id == mid) & (batches.days_left > 0)].itertuples():
            take = min(wanted, b.quantity)
            if take:
                cur.execute("UPDATE batches SET quantity=quantity-%s WHERE batch_id=%s", (take, b.batch_id))
                cur.execute("INSERT INTO sales (sale_date, medicine_id, batch_id, quantity, unit_price) "
                            "VALUES (%s,%s,%s,%s,%s)",
                            (today.date(), mid, b.batch_id, take, float(med.selling_price.iloc[0])))
                wanted -= take
        con.commit()
    flash("Sale recorded")
    return redirect("/inventory")


@app.route("/<page>")
def report(page):
    if page not in ("expiry", "forecast", "restock", "suppliers", "models"):
        abort(404)
    _, meds, batches, _ = analyse(query)
    if page == "expiry":
        title, note = "Expiry Monitor", "Risk = ML prediction. Days left and Expired = date rules. Sell top rows first (FEFO)."
        t = batches.sort_values("expiry_date")[["name", "batch_number", "expiry_date", "days_left", "quantity", "value", "risk", "level"]]
    elif page == "forecast":
        title, note = "Demand Forecast", "ML predictions of units for the next 7 and 30 days."
        t = meds.sort_values("forecast30", ascending=False)[["name", "category", "forecast7", "forecast30"]]
    elif page == "restock":
        title, note = "Stockout Alerts and Restocking", "Risk = ML prediction. Cover days, order quantity and order date = calculations."
        t = meds.sort_values("risk", ascending=False)[["name", "supplier", "stock", "cover", "risk", "level", "order_qty", "order_in"]]
    elif page == "suppliers":
        title, note = "Suppliers", "Lead days = average delivery time up to 2025."
        t = query("SELECT name, phone, email, address, lead_days FROM suppliers")
    else:
        title, note = "Model Comparison", "Test results on 2026 data. 'chosen' was picked on 2025 validation data."
        t = pd.read_csv("models/comparison.csv").fillna("")
    if "risk" in t:
        t = t.assign(risk=(t.risk * 100).round().astype(int).astype(str) + "%")
    return render_template("table.html", title=title, note=note, columns=list(t.columns),
                           rows=t.round(3).values.tolist())


if __name__ == "__main__":
    app.run()
