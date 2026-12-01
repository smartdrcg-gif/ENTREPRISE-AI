"""Réapprovisionnement : quoi commander aujourd'hui, par produit et par site.

La demande prévue vient du modèle de ventes ; le stock, les commandes en cours et
les délais viennent du canonique. La proposition n'est jamais envoyée.
"""

from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Annotated

import numpy as np
import pandas as pd
import yaml
from ea_learning.source import Source
from ortools.sat.python import cp_model
from pydantic import BaseModel, ConfigDict, Field

Positive = Annotated[float, Field(gt=0)]
AtLeastOne = Annotated[int, Field(ge=1)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ScenarioAssumptions(Strict):
    fx_volume_elasticity: Annotated[float, Field(ge=-5, le=5)]
    employer_charge_rate: Annotated[float, Field(ge=0, le=1)]


class ReplenishmentConfig(Strict):
    service_level: Annotated[float, Field(gt=0.5, lt=1)]
    review_period_days: AtLeastOne
    max_cover_days: AtLeastOne
    lead_history_days: AtLeastOne
    demand_history_days: Annotated[int, Field(ge=7)]
    default_lead_days: AtLeastOne
    budget_usd: Annotated[float, Field(ge=0)] | None
    safety_priority: Positive
    scenarios: ScenarioAssumptions


def load_config(path: str | Path) -> ReplenishmentConfig:
    with open(path, encoding="utf-8") as handle:
        return ReplenishmentConfig.model_validate(yaml.safe_load(handle))


@dataclass(frozen=True)
class Proposal:
    lines: pd.DataFrame  # une ligne par produit × site
    budget_usd: float | None
    as_of: pd.Timestamp

    @property
    def orders(self) -> pd.DataFrame:
        return self.lines[self.lines["quantity"] > 0]


def lead_times(source: Source, config: ReplenishmentConfig) -> pd.DataFrame:
    """Délai moyen et écart-type observés par fournisseur (commandes déjà reçues)."""
    last = source.days[-1]
    since = last - pd.Timedelta(days=config.lead_history_days)
    arrival = source["goods_receipt"].groupby("purchase_order_id")["date"].first()
    orders = source["purchase_order"]
    received = orders.assign(received=orders["purchase_order_id"].map(arrival))
    received = received[received["received"].notna() & (received["received"] >= since)]
    days = (received["received"] - received["date"]).dt.days
    stats = days.groupby(received["supplier_id"]).agg(["mean", "std"])
    stats = stats.reindex(sorted(source["supplier"]["supplier_id"]))
    return stats.fillna({"mean": config.default_lead_days, "std": 0.0})


def _stock_position(source: Source) -> tuple[pd.Series, pd.Series]:
    """Stock disponible et quantités commandées non reçues, par (site, produit)."""
    site_of = source["warehouse"].set_index("warehouse_id")["site_id"]
    moves = source["stock_movement"]
    on_hand = moves.groupby([moves["warehouse_id"].map(site_of), "product_id"])["quantity"].sum()
    on_hand.index.names = ["site_id", "product_id"]

    orders = source["purchase_order"][["purchase_order_id", "warehouse_id"]]
    ordered = source["purchase_line"].merge(orders, on="purchase_order_id")
    received = (
        source["goods_receipt"].groupby(["purchase_order_id", "product_id"])["quantity"].sum()
    )
    keys = pd.MultiIndex.from_frame(ordered[["purchase_order_id", "product_id"]])
    pending = ordered["quantity"] - received.reindex(keys).fillna(0).to_numpy()
    on_order = (
        pending.clip(lower=0)
        .groupby([ordered["warehouse_id"].map(site_of), ordered["product_id"]])
        .sum()
    )
    on_order.index.names = ["site_id", "product_id"]
    return on_hand, on_order


def _fit_budget(lines: pd.DataFrame, config: ReplenishmentConfig) -> np.ndarray:
    """Répartit un budget insuffisant : le stock de sécurité d'abord, selon la marge."""
    model = cp_model.CpModel()
    cost = np.round(lines["unit_cost_usd"].to_numpy() * 100).astype(int)
    margin = np.maximum(lines["unit_margin_usd"].to_numpy(), 0.01)
    quantities, gains = [], []
    for i, row in enumerate(lines.itertuples()):
        urgent = int(min(row.needed, row.urgent))
        first = model.new_int_var(0, urgent, f"u{i}")
        rest = model.new_int_var(0, int(row.needed) - urgent, f"r{i}")
        quantities.append((first, rest))
        # Valeur d'une unité par dollar dépensé, comparable entre produits.
        value = int(round(margin[i] * 10_000))
        gains.append(int(value * config.safety_priority) * first + value * rest)
    model.add(
        sum(int(cost[i]) * (a + b) for i, (a, b) in enumerate(quantities))
        <= int(config.budget_usd * 100)
    )
    model.maximize(sum(gains))
    solver = cp_model.CpSolver()
    solver.parameters.max_deterministic_time = 10
    solver.parameters.num_workers = 8
    solver.parameters.interleave_search = True
    if solver.solve(model) not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise ValueError("aucune répartition du budget trouvée")
    return np.array([solver.value(a) + solver.value(b) for a, b in quantities])


def propose(source: Source, forecast: pd.DataFrame, config: ReplenishmentConfig) -> Proposal:
    """`forecast` : series_id (« site/produit »), horizon, forecast (unités par jour)."""
    as_of = source.days[-1]
    leads = lead_times(source, config)
    on_hand, on_order = _stock_position(source)
    products = source["product"].set_index("product_id")
    terms = source["supplier"].set_index("supplier_id")["payment_terms_days"].fillna(0)
    moves = source["stock_movement"].sort_values("date", kind="stable")
    cost = moves.groupby("product_id")["unit_cost_original"].last()
    price = (
        source["price_list"].sort_values("valid_from").groupby("product_id")["amount_usd"].last()
    )
    recent = source["sales_line"]
    recent = recent[recent["date"] > as_of - pd.Timedelta(days=config.demand_history_days)]
    daily = (
        recent.pivot_table(
            index="date", columns=["site_id", "product_id"], values="quantity", aggfunc="sum"
        )
        .reindex(pd.date_range(end=as_of, periods=config.demand_history_days))
        .fillna(0)
    )
    spread = daily.std()

    demand = forecast.pivot_table(index="series_id", columns="horizon", values="forecast")
    z = NormalDist().inv_cdf(config.service_level)
    rows = []
    for series_id, ahead in demand.iterrows():
        site, product = series_id.split("/")
        supplier = products.at[product, "supplier_id"]
        lead_mean, lead_std = leads.loc[supplier, ["mean", "std"]]
        cover = int(np.ceil(lead_mean)) + config.review_period_days
        if cover > ahead.index.max():
            raise ValueError("la prévision ne couvre pas le délai de livraison")
        values = ahead.sort_index().to_numpy()
        during = float(values[:cover].sum())
        average = during / cover
        sigma = float(spread.get((site, product), 0.0))
        safety = z * np.sqrt(cover * sigma**2 + (average * lead_std) ** 2)
        stock = float(on_hand.get((site, product), 0))
        coming = float(on_order.get((site, product), 0))
        position = stock + coming
        target = during + safety
        ceiling = max(average * config.max_cover_days, target - safety)
        needed = int(np.ceil(max(0.0, min(target, ceiling) - position)))
        # Part indispensable avant la prochaine livraison possible.
        urgent = int(np.ceil(max(0.0, values[: int(np.ceil(lead_mean))].sum() - position)))
        cumulated = np.cumsum(values)
        short = np.flatnonzero(cumulated > stock)
        arrival = as_of + pd.Timedelta(days=max(1, round(float(lead_mean))))
        rows.append(
            {
                "site_id": site,
                "product_id": product,
                "supplier_id": supplier,
                "on_hand": stock,
                "on_order": coming,
                "forecast_demand": during,
                "safety_stock": float(safety),
                "cover_days": cover,
                # Jours avant rupture avec le seul stock présent.
                "days_of_stock": int(short[0]) if len(short) else len(values),
                "needed": needed,
                "urgent": min(needed, max(urgent, 0)),
                "unit_cost_usd": float(cost[product]),
                "unit_margin_usd": float(price.get(product, cost[product]) - cost[product]),
                "expected_arrival": arrival,
                "payment_date": arrival + pd.Timedelta(days=int(terms[supplier])),
            }
        )
    lines = pd.DataFrame(rows)
    quantity = lines["needed"].to_numpy()
    budget = config.budget_usd
    if budget is not None and float(quantity @ lines["unit_cost_usd"]) > budget:
        quantity = _fit_budget(lines, config)
    lines = lines.assign(quantity=quantity, cost_usd=quantity * lines["unit_cost_usd"])
    return Proposal(lines, budget, as_of)
