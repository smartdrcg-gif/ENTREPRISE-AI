"""Tables analytiques journalières, construites uniquement à partir du canonique."""

import pandas as pd

from .zones import DataLake


def _daily_sales(lake: DataLake, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Grille complète jour × site × produit : un jour sans vente vaut zéro."""
    lines = lake.read_canonical(
        "sales_line", ["date", "site_id", "product_id", "quantity", "amount_usd"]
    )
    key = ["date", "site_id", "product_id"]
    totals = lines.groupby(key)[["quantity", "amount_usd"]].sum()
    grid = pd.MultiIndex.from_product(
        [
            days,
            sorted(lake.read_canonical("site")["site_id"]),
            sorted(lake.read_canonical("product")["product_id"]),
        ],
        names=key,
    )
    totals.index = totals.index.set_levels(totals.index.levels[0].as_unit(days.unit), level=0)
    return totals.reindex(grid, fill_value=0).reset_index()


def _daily_cash(lake: DataLake) -> pd.DataFrame:
    """Trésorerie consolidée ; les conversions entre devises ne sont pas des flux réels."""
    positions = lake.read_canonical("cash_position")
    daily = positions.groupby("date")[["amount_usd", "fx_revaluation_usd"]].sum()
    daily = daily.rename(columns={"amount_usd": "closing_usd"})
    payments = lake.read_canonical("payment", ["date", "direction", "category", "amount_usd"])
    real = payments[payments["category"] != "fx_conversion"]
    flows = real.pivot_table(
        index="date", columns="direction", values="amount_usd", aggfunc="sum"
    ).reindex(index=daily.index, columns=["in", "out"], fill_value=0)
    daily["inflows_usd"] = flows["in"].fillna(0)
    daily["outflows_usd"] = flows["out"].fillna(0)
    return daily.reset_index()


def _daily_workload(lake: DataLake) -> pd.DataFrame:
    workload = lake.read_canonical("workload_day")
    columns = [
        "date", "site_id", "department_id", "new_hours", "hours_needed", "capacity_hours",
        "overtime_hours", "backlog_hours", "scheduled_employees", "present_employees",
    ]  # fmt: skip
    return workload[columns].sort_values(columns[:3], ignore_index=True)


def build_analytics(lake: DataLake) -> dict[str, pd.DataFrame]:
    days = pd.DatetimeIndex(sorted(lake.read_canonical("fx_rate", ["date"])["date"].unique()))
    return {
        "daily_sales": _daily_sales(lake, days),
        "daily_cash": _daily_cash(lake),
        "daily_workload": _daily_workload(lake),
    }
