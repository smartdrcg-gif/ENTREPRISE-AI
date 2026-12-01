"""Cas construits à la main, dont les quantités attendues se calculent."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ea_learning.source import Source
from ea_optim.replenishment import ReplenishmentConfig, lead_times, load_config, propose

ROOT = Path(__file__).resolve().parents[3]
LAST = pd.Timestamp("2024-06-30")


def settings(**changes) -> ReplenishmentConfig:
    data = load_config(ROOT / "configs" / "replenishment.yaml").model_dump()
    return ReplenishmentConfig.model_validate(data | changes)


def make_source(stock=(0, 0), pending=0, daily=10) -> Source:
    """Deux produits, un site, un fournisseur livrant toujours en 7 jours."""
    days = pd.date_range(end=LAST, periods=120)
    products = ["P1", "P2"]
    sales = pd.DataFrame(
        [
            {"date": d, "site_id": "S1", "product_id": p, "quantity": daily}
            for d in days[-90:]
            for p in products
        ]
    )
    ordered = days[-30]
    orders = [("PO1", ordered), ("PO2", LAST - pd.Timedelta(days=1))]
    return Source(
        {
            "fx_rate": pd.DataFrame({"date": days}),
            "sales_line": sales,
            "supplier": pd.DataFrame({"supplier_id": ["F1"], "payment_terms_days": [30]}),
            "product": pd.DataFrame({"product_id": products, "supplier_id": "F1"}),
            "warehouse": pd.DataFrame({"warehouse_id": ["W1"], "site_id": ["S1"]}),
            "stock_movement": pd.DataFrame(
                {
                    "date": LAST,
                    "warehouse_id": "W1",
                    "product_id": products,
                    "quantity": list(stock),
                    "unit_cost_original": [2.0, 4.0],
                }
            ),
            "price_list": pd.DataFrame(
                {"valid_from": days[0], "product_id": products, "amount_usd": [5.0, 4.5]}
            ),
            "purchase_order": pd.DataFrame(
                {
                    "purchase_order_id": [o for o, _ in orders],
                    "date": [d for _, d in orders],
                    "warehouse_id": "W1",
                    "supplier_id": "F1",
                }
            ),
            "purchase_line": pd.DataFrame(
                {
                    "purchase_order_id": ["PO1", "PO2"],
                    "product_id": ["P1", "P1"],
                    "quantity": [50, max(pending, 1)],
                }
            ),
            "goods_receipt": pd.DataFrame(
                {
                    "purchase_order_id": ["PO1"],
                    "product_id": ["P1"],
                    "quantity": [50],
                    "date": [ordered + pd.Timedelta(days=7)],
                }
            ),
        }
    )


def forecast(daily=10.0, days=60) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"series_id": f"S1/{p}", "horizon": h, "forecast": daily}
            for p in ("P1", "P2")
            for h in range(1, days + 1)
        ]
    )


def test_lead_time_is_learned_from_receipts():
    stats = lead_times(make_source(), settings())
    assert stats.loc["F1", "mean"] == 7 and stats.loc["F1", "std"] == 0


def test_order_covers_lead_time_and_review():
    # Demande régulière : (7 j de délai + 7 j de revue) × 10, sans stock de sécurité.
    lines = propose(make_source(pending=1), forecast(), settings()).lines
    lines = lines.set_index("product_id")
    assert lines.loc["P2", "quantity"] == 140
    assert lines.loc["P1", "quantity"] == 139  # une unité déjà commandée
    assert lines.loc["P2", "days_of_stock"] == 0
    assert lines.loc["P2", "payment_date"] == LAST + pd.Timedelta(days=37)


def test_enough_stock_means_no_order():
    proposal = propose(make_source(stock=(500, 500)), forecast(), settings())
    assert proposal.orders.empty


def test_pending_orders_count_as_stock():
    lines = propose(make_source(pending=200), forecast(), settings()).lines
    assert lines.set_index("product_id").loc["P1", "quantity"] == 0


def test_higher_service_level_never_orders_less():
    source = make_source(pending=1)
    # Un jour faible, un jour fort, pour les deux produits.
    source.tables["sales_line"]["quantity"] = np.repeat(np.resize([2, 18], 90), 2)
    low = propose(source, forecast(), settings(service_level=0.8)).lines["quantity"]
    high = propose(source, forecast(), settings(service_level=0.99)).lines["quantity"]
    assert (high > low).all()


def test_cover_ceiling():
    lines = propose(make_source(), forecast(), settings(max_cover_days=14)).lines
    assert (lines["quantity"] <= 140).all()


def test_budget_is_respected_and_favours_margin():
    source = make_source(pending=1)
    proposal = propose(source, forecast(), settings(budget_usd=100.0))
    assert proposal.lines["cost_usd"].sum() <= 100 + 1e-6
    lines = proposal.lines.set_index("product_id")
    # P1 rapporte 3 USD pour 2 investis ; P2 seulement 0,5 pour 4.
    assert lines.loc["P1", "quantity"] == 50 and lines.loc["P2", "quantity"] == 0
    assert propose(source, forecast(), settings(budget_usd=0.0)).orders.empty


def test_short_forecast_is_refused():
    with pytest.raises(ValueError, match="ne couvre pas"):
        propose(make_source(), forecast(days=5), settings())
