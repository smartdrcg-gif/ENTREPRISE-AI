"""Causalité vérifiable : à graine égale, on ne change qu'une cause à la fois."""

import pandas as pd
import pytest
from ea_sim.engine import simulate
from sim_helpers import with_changes


@pytest.fixture(scope="module")
def reference(short_config):
    return simulate(short_config).tables


def test_sales_drive_logistics_hours(tables):
    work = tables["workload_daily"].query("department_id == 'DEP-LOGISTIQUE'")
    daily = work.groupby("date")[["units_sold", "new_hours"]].sum()
    assert daily["units_sold"].corr(daily["new_hours"]) > 0.9


def test_fx_shock_lowers_demand(short_config, reference):
    shocked = simulate(
        with_changes(short_config, economy__fx_shocks=[{"date": "2023-06-01", "change": 0.25}])
    ).tables

    def demand(tables, start, end):
        sold = tables["sales_lines"].query("@start <= date < @end")["quantity"].sum()
        lost = tables["lost_sales"].query("@start <= date < @end")["lost_quantity"].sum()
        return sold + lost

    before = pd.Timestamp("2023-04-01"), pd.Timestamp("2023-06-01")
    after = pd.Timestamp("2023-06-01"), pd.Timestamp("2023-07-13")
    assert demand(shocked, *before) == demand(reference, *before)
    assert demand(shocked, *after) < 0.96 * demand(reference, *after)


def test_longer_dso_hurts_cash_not_revenue(short_config, reference):
    mean = short_config.payments.dso_days_mean
    slow = simulate(with_changes(short_config, payments__dso_days_mean=mean * 2)).tables
    pd.testing.assert_frame_equal(slow["sales_lines"], reference["sales_lines"])
    pd.testing.assert_frame_equal(slow["invoices"], reference["invoices"])

    def cash(tables):
        return tables["cash_positions"].groupby("date")["amount_usd"].sum()

    assert cash(slow).iloc[-1] < cash(reference).iloc[-1]
    assert cash(slow).mean() < cash(reference).mean()


def test_customer_loss_scenario(short_config, reference):
    changed = simulate(
        with_changes(
            short_config,
            scenarios=[{"type": "customer_loss", "date": "2023-05-01", "customer_rank": 1}],
        )
    ).tables
    customers = reference["customers"]
    volume = customers["purchase_weight"] * customers["purchase_probability"]
    lost = customers.loc[volume.idxmax(), "customer_id"]
    orders = changed["sales_orders"]
    orders = orders[orders["customer_id"] == lost]
    before = reference["sales_orders"]
    assert ((before["customer_id"] == lost) & (before["date"] >= "2023-05-01")).any()
    assert (orders["date"] < pd.Timestamp("2023-05-01")).all()


def test_supplier_disruption_scenario(short_config, reference):
    changed = simulate(
        with_changes(
            short_config,
            scenarios=[
                {
                    "type": "supplier_disruption",
                    "date": "2023-04-01",
                    "days": 60,
                    "supplier_index": 1,
                    "lead_time_multiplier": 4.0,
                }
            ],
        )
    ).tables

    def lead(tables):
        orders = tables["purchase_orders"].query(
            "supplier_id == 'SUP-0001' and '2023-04-01' <= date < '2023-05-31'"
        )
        return orders["lead_time_days"].mean()

    assert lead(changed) > 3 * lead(reference)
