"""Model inputs. Training and the web app both use these, so they always match."""
import pandas as pd

DEMAND = ["last7", "prev7", "last30", "month"]
EXPIRY = ["days_left", "quantity", "ahead", "avg7", "avg30", "cover_ratio"]
STOCKOUT = ["stock", "avg7", "avg30", "lead_days", "cover_days"]


def demand_table(daily):
    """daily: one row per date (index), one column per medicine (units sold)."""
    last7, last30 = daily.rolling(7).sum(), daily.rolling(30).sum()
    table = pd.concat({"last7": last7, "prev7": last7.shift(7), "last30": last30}, axis=1)
    table = table.stack(future_stack=True).rename_axis(["date", "medicine_id"]).dropna().reset_index()
    table["month"] = table["date"].dt.month
    return table


def expiry_row(days_left, quantity, ahead, avg7, avg30):
    # ahead = units in batches that expire earlier and will be sold first (FEFO)
    cover = (quantity + ahead) / (max(avg30, 0.1) * max(days_left, 1))
    return dict(days_left=days_left, quantity=quantity, ahead=ahead,
                avg7=avg7, avg30=avg30, cover_ratio=cover)


def stockout_row(stock, avg7, avg30, lead_days):
    return dict(stock=stock, avg7=avg7, avg30=avg30, lead_days=lead_days,
                cover_days=stock / max(avg30, 0.1))
