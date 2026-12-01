"""Signaux journaliers par famille, calculés uniquement avec le passé.

Chaque ligne décrit une entité un jour donné : un score statistique (écart au
comportement habituel, positif quand la situation se dégrade), les variables de
l'Isolation Forest (préfixe `x_`) et l'impact financier estimé.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.stats import binom

from ..source import Source
from .config import AnomalyConfig

COLUMNS = ("date", "entity_id", "site_id", "score", "impact_usd", "observed", "expected")
ABSENCE_WINDOW = 5
EXPENSE_WINDOW = 14
CHURN_MIN_ORDERS = 10
MIN_HISTORY = 20


def robust_center(values: np.ndarray, floor: float) -> tuple[float, float]:
    """Médiane et écart-type robuste (écart absolu médian), jamais sous `floor`."""
    median = float(np.median(values))
    spread = 1.4826 * float(np.median(np.abs(values - median)))
    return median, max(spread, floor)


def _frame(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=list(COLUMNS))
    return pd.DataFrame(rows)


def expense(source: Source, config: AnomalyConfig) -> pd.DataFrame:
    """Dépense inhabituelle, isolée ou cumulée, sur un centre de coût."""
    payments = source["payment"]
    spent = payments[payments["category"] == "operating_expense"]
    days = source.days
    history = pd.Timedelta(days=config.history_days)
    rows = []
    for center, group in spent.groupby("cost_center_id", sort=True):
        daily = group.groupby("date")["amount_usd"].agg(["sum", "max"]).reindex(days)
        window = daily["sum"].fillna(0).rolling(EXPENSE_WINDOW, min_periods=1).sum()
        dates = group["date"].to_numpy()
        logs = np.log(group["amount_usd"].to_numpy())
        for day, row in daily.dropna().iterrows():
            past = logs[(dates < day) & (dates >= day - history)]
            if len(past) < MIN_HISTORY:
                continue
            median, spread = robust_center(past, 0.1)
            single = (np.log(row["max"]) - median) / spread
            before = window[
                (window.index <= day - pd.Timedelta(days=EXPENSE_WINDOW))
                & (window.index >= max(day - history, days[EXPENSE_WINDOW - 1]))
            ].to_numpy()
            cumulated, usual = 0.0, np.nan
            if len(before) >= MIN_HISTORY:
                usual, width = robust_center(before, 0.1 * float(np.median(before)) + 1)
                cumulated = (window[day] - usual) / width
            typical = float(np.exp(median))
            by_total = cumulated > single
            rows.append(
                {
                    "date": day,
                    "entity_id": center,
                    "site_id": None,
                    "score": max(single, cumulated),
                    "impact_usd": max(0.0, float(row["max"]) - typical),
                    "observed": float(window[day] if by_total else row["max"]),
                    "expected": float(usual if by_total else typical),
                    "basis": "cumul" if by_total else "dépense",
                    "x_single": single,
                    "x_cumulated": cumulated,
                    "x_day_total": float(row["sum"]) / typical,
                }
            )
    return _frame(rows)


def site_activity(source: Source, config: AnomalyConfig) -> pd.DataFrame:
    """Chute des ventes ou travail qui s'accumule sur un site.

    La capacité horaire n'est volontairement pas utilisée : dans le simulateur elle
    traduit directement la panne, ce qu'un système réel ne mesure généralement pas.
    """
    sales = source["sales_line"]
    workload = source["workload_day"]
    history = config.history_days
    rows = []
    for site, work in workload.groupby("site_id", sort=True):
        daily = work.groupby("date")[["backlog_hours", "hours_needed", "scheduled_employees"]].sum()
        daily = daily[daily["scheduled_employees"] > 0]
        site_sales = sales[sales["site_id"] == site].groupby("date")[["quantity", "amount_usd"]]
        daily = daily.join(site_sales.sum()).fillna({"quantity": 0, "amount_usd": 0})
        weekday = daily.index.day_of_week
        for column in ("quantity", "backlog_hours"):
            # Valeur habituelle : médiane des huit derniers jours ouverts de même nom.
            daily[f"usual_{column}"] = daily.groupby(weekday)[column].transform(
                lambda s: s.shift().rolling(8, min_periods=4).median()
            )
        daily["drop"] = 1 - daily["quantity"] / daily["usual_quantity"]
        daily["extra"] = daily["backlog_hours"] - daily["usual_backlog_hours"]
        price = daily["amount_usd"].rolling(28, min_periods=7).sum().shift()
        price = price / daily["quantity"].rolling(28, min_periods=7).sum().shift()
        for position, (day, row) in enumerate(daily.iterrows()):
            past = daily.iloc[max(0, position - history) : position]
            drops = past["drop"].dropna().to_numpy()
            extras = past["extra"].dropna().to_numpy()
            if len(drops) < MIN_HISTORY or np.isnan(row["drop"]):
                continue
            _, drop_spread = robust_center(drops, 0.05)
            work_floor = 0.1 * float(past["hours_needed"].median()) + 1
            _, extra_spread = robust_center(extras, work_floor)
            drop_score = row["drop"] / drop_spread
            backlog_score = row["extra"] / extra_spread
            missing = max(0.0, row["usual_quantity"] - row["quantity"])
            rows.append(
                {
                    "date": day,
                    "entity_id": site,
                    "site_id": site,
                    "score": max(drop_score, backlog_score),
                    "impact_usd": float(missing * np.nan_to_num(price.get(day, 0.0))),
                    "observed": float(row["quantity"]),
                    "expected": float(row["usual_quantity"]),
                    "x_drop": drop_score,
                    "x_backlog": backlog_score,
                }
            )
    return _frame(rows)


def absence(source: Source, config: AnomalyConfig) -> pd.DataFrame:
    """Nombre d'absences improbable dans une équipe sur quelques jours."""
    shifts = source["shift"]
    absences = source["absence"][["employee_id", "date"]].assign(absent=1)
    merged = shifts.merge(absences, on=["employee_id", "date"], how="left").fillna({"absent": 0})
    hourly = source["contract"].set_index("employee_id")["amount_usd"] / 208
    merged["cost"] = merged["absent"] * 8 * merged["employee_id"].map(hourly)
    rows = []
    for (site, department), group in merged.groupby(["site_id", "department_id"], sort=True):
        daily = group.groupby("date").agg(
            scheduled=("absent", "size"), absent=("absent", "sum"), cost=("cost", "sum")
        )
        recent = daily.rolling(ABSENCE_WINDOW, min_periods=ABSENCE_WINDOW).sum()
        # Référence : la période précédant la fenêtre observée.
        base = daily.rolling(config.history_days, min_periods=40).sum().shift(ABSENCE_WINDOW)
        rate = (base["absent"] / base["scheduled"]).clip(lower=0.01)
        valid = rate.notna() & recent["absent"].notna()
        k, n = recent.loc[valid, "absent"], recent.loc[valid, "scheduled"]
        probability = binom.sf(k.to_numpy() - 1, n.to_numpy().astype(int), rate[valid].to_numpy())
        surprise = -np.log10(np.clip(probability, 1e-12, 1))
        for day, score, count, size, usual in zip(
            k.index, surprise, k, n, rate[valid], strict=True
        ):
            rows.append(
                {
                    "date": day,
                    "entity_id": f"{site}/{department}",
                    "site_id": site,
                    "score": float(score),
                    "impact_usd": float(daily.at[day, "cost"]),
                    "observed": count / size,
                    "expected": float(usual),
                    "x_rate": count / size,
                    "x_excess": count - usual * size,
                    "x_surprise": float(score),
                }
            )
    return _frame(rows)


def stock(source: Source, config: AnomalyConfig) -> pd.DataFrame:
    """Manquant d'inventaire très supérieur aux écarts habituels."""
    counts = source["inventory_count"]
    site = source["warehouse"].set_index("warehouse_id")["site_id"]
    moves = source["stock_movement"]
    cost = moves.groupby("product_id")["unit_cost_original"].first()
    counts = counts.sort_values(["date", "count_id"], kind="stable")
    rows = []
    for day, group in counts.groupby("date", sort=True):
        past = counts.loc[(counts["date"] < day) & (counts["difference"] != 0), "difference"]
        if len(past) < 10:
            continue
        usual = max(1.0, float(np.quantile(np.abs(past), 0.95)))
        for row in group[group["difference"] < 0].itertuples():
            missing = -row.difference
            site_id = site[row.warehouse_id]
            share = missing / max(row.theoretical_quantity, 1)
            rows.append(
                {
                    "date": day,
                    "entity_id": f"{site_id}/{row.product_id}",
                    "site_id": site_id,
                    "score": missing / usual,
                    "impact_usd": float(missing * cost[row.product_id]),
                    "observed": float(missing),
                    "expected": usual,
                    "x_missing": float(missing),
                    "x_share": share,
                    "x_value": float(missing * cost[row.product_id]),
                }
            )
    return _frame(rows)


def supplier(source: Source, config: AnomalyConfig) -> pd.DataFrame:
    """Commandes qui attendent bien plus longtemps que d'habitude chez un fournisseur."""
    orders = source["purchase_order"]
    arrival = source["goods_receipt"].groupby("purchase_order_id")["date"].first()
    orders = orders.assign(received=orders["purchase_order_id"].map(arrival))
    days = source.days
    start = days[0]
    never = len(days) + 1
    rows = []
    for supplier_id, group in orders.groupby("supplier_id", sort=True):
        ordered = (group["date"] - start).dt.days.to_numpy()
        received = (group["received"] - start).dt.days.fillna(never).to_numpy().astype(int)
        amount = group["amount_usd"].to_numpy()
        lead = received - ordered
        for t, day in enumerate(days):
            done = (received < t) & (received >= t - config.history_days)
            if done.sum() < 8:
                continue
            current = (ordered <= t) & (received >= t)
            if not current.any():
                continue
            usual, spread = robust_center(lead[done], 2.0)
            age = t - ordered[current]
            late = age > usual + spread
            rows.append(
                {
                    "date": day,
                    "entity_id": supplier_id,
                    "site_id": None,
                    "score": float((age.max() - usual) / spread),
                    "impact_usd": float(amount[current][late].sum()),
                    "observed": float(age.max()),
                    "expected": usual,
                    "x_oldest": float((age.max() - usual) / spread),
                    "x_late_orders": float(late.sum()),
                    "x_late_share": float(late.mean()),
                }
            )
    return _frame(rows)


def churn(source: Source, config: AnomalyConfig) -> pd.DataFrame:
    """Silence improbable d'un client habituellement actif."""
    orders = source["sales_order"]
    days = source.days
    open_days = pd.DatetimeIndex(sorted(source["shift"]["date"].unique()))
    open_days = open_days[open_days.isin(days)]
    bought = (
        orders.pivot_table(index="date", columns="customer_id", values="amount_usd", aggfunc="sum")
        .reindex(open_days)
        .fillna(0)
    )
    active = (bought > 0).to_numpy()
    position = np.arange(len(open_days))[:, None]
    count = active.cumsum(axis=0)
    last = np.maximum.accumulate(np.where(active, position, -1), axis=0)
    first = np.where(active.any(axis=0), active.argmax(axis=0), len(open_days))
    silence = position - last
    # Fréquence d'achat observée entre le premier et le dernier achat connus.
    span = np.maximum(last - first + 1, 1)
    frequency = np.clip((count - 1) / np.maximum(span - 1, 1), 1e-3, 0.95)
    surprise = -silence * np.log10(1 - frequency)
    monthly = bought.rolling(150, min_periods=1).sum().to_numpy() / 5
    eligible = (count >= CHURN_MIN_ORDERS) & (silence > 0)
    rows_index, columns_index = np.nonzero(eligible)
    at_last = last[rows_index, columns_index]
    return pd.DataFrame(
        {
            "date": open_days[rows_index],
            "entity_id": bought.columns.to_numpy()[columns_index],
            "site_id": None,
            "score": surprise[rows_index, columns_index],
            # Chiffre d'affaires mensuel habituel, mesuré avant le silence.
            "impact_usd": monthly[at_last, columns_index],
            "observed": silence[rows_index, columns_index].astype(float),
            "expected": 1 / frequency[rows_index, columns_index],
            "episode": at_last,
            "x_surprise": surprise[rows_index, columns_index],
            "x_silence": silence[rows_index, columns_index].astype(float),
            "x_frequency": frequency[rows_index, columns_index],
        }
    )


BUILDERS: dict[str, Callable[[Source, AnomalyConfig], pd.DataFrame]] = {
    "expense": expense,
    "site_activity": site_activity,
    "absence": absence,
    "stock": stock,
    "supplier": supplier,
    "churn": churn,
}


def build_signals(source: Source, config: AnomalyConfig) -> dict[str, pd.DataFrame]:
    """Signaux de chaque famille, après la période d'observation initiale."""
    first_alert = source.days[0] + pd.Timedelta(days=config.warmup_days)
    signals = {}
    for family, builder in BUILDERS.items():
        frame = builder(source, config)
        signals[family] = frame.sort_values(["date", "entity_id"], kind="stable").reset_index(
            drop=True
        )
        signals[family].attrs["first_alert"] = first_alert
    return signals
