"""Invariants métier sur le profil de distribution complet."""

import numpy as np
import pandas as pd
from ea_sim.context import build_context

MONEY = {"amount_original", "currency", "fx_rate", "amount_usd"}
STOCK_KEY = ["site_id", "product_id"]


def _daily_stock(tables) -> pd.DataFrame:
    """Stock de fin de journée par jour × (site, produit)."""
    moves = tables["stock_movements"]
    daily = moves.pivot_table(
        index="date", columns=STOCK_KEY, values="quantity", aggfunc="sum", fill_value=0
    )
    return daily.reindex(tables["fx_rates"]["date"], fill_value=0).cumsum()


def test_every_table_has_tenant(tables):
    for name, frame in tables.items():
        assert (frame["tenant_id"] == "SIM-0001").all(), name


def test_amounts_follow_currency_convention(tables):
    checked = 0
    for name, frame in tables.items():
        if "amount_usd" not in frame or "amount_original" not in frame:
            continue
        assert MONEY <= set(frame.columns), name
        assert frame["currency"].isin(["USD", "CDF"]).all(), name
        assert (frame.loc[frame["currency"] == "USD", "fx_rate"] == 1).all(), name
        assert np.allclose(
            frame["amount_usd"], frame["amount_original"] / frame["fx_rate"], atol=0.01
        ), name
        checked += 1
    assert checked >= 8


def test_stock_is_never_negative_and_sales_fit_stock(tables):
    # Les réceptions du jour arrivent après les ventes : la veille doit suffire.
    stock = _daily_stock(tables)
    assert (stock >= 0).all().all()
    sales = tables["stock_movements"].query("movement_type == 'sale'")
    sold = -sales.pivot_table(
        index="date", columns=STOCK_KEY, values="quantity", aggfunc="sum", fill_value=0
    ).reindex(index=stock.index, columns=stock.columns, fill_value=0)
    available = stock.shift(1)
    available.iloc[0] = stock.iloc[0] + sold.iloc[0]
    assert (sold <= available).all().all()


def test_sales_match_stock_movements_and_demand(tables):
    key = ["date", *STOCK_KEY]
    sold = tables["sales_lines"].groupby(key)["quantity"].sum()
    moves = tables["stock_movements"].query("movement_type == 'sale'")
    pd.testing.assert_series_equal(sold, -moves.groupby(key)["quantity"].sum(), check_names=False)
    lost = tables["lost_sales"]
    total_lost = lost.groupby(key)["lost_quantity"].sum()
    demand = lost.groupby(key)["demand_quantity"].first()
    assert (total_lost + sold.reindex(total_lost.index, fill_value=0) == demand).all()


def test_final_stock_balances(tables):
    moves = tables["stock_movements"]
    by_type = moves.pivot_table(
        index=STOCK_KEY, columns="movement_type", values="quantity", aggfunc="sum", fill_value=0
    )
    expected = (
        by_type["initial"] + by_type["receipt"] + by_type["sale"] + by_type.get("adjustment", 0)
    )
    pd.testing.assert_series_equal(
        moves.groupby(STOCK_KEY)["quantity"].sum(), expected, check_names=False
    )
    receipts = tables["goods_receipts"].groupby(STOCK_KEY)["quantity"].sum()
    assert (by_type.loc[receipts.index, "receipt"] == receipts).all()
    adjustments = tables["inventory_counts"]["difference"].sum()
    assert moves.query("movement_type == 'adjustment'")["quantity"].sum() == adjustments


def test_no_sale_when_closed(tables, base_config):
    context = build_context(base_config)
    closed = context.dates[~context.is_open]
    assert len(closed) > 0
    assert not tables["sales_lines"]["date"].isin(closed).any()
    assert not tables["shifts"]["date"].isin(closed).any()


def test_order_totals_match_lines_and_invoices(tables):
    lines = tables["sales_lines"].groupby("order_id")["amount_original"].sum()
    orders = tables["sales_orders"].set_index("order_id")["amount_original"]
    invoices = tables["invoices"].set_index("order_id")["amount_original"]
    assert np.allclose(lines.reindex(orders.index), orders, atol=0.01)
    assert np.allclose(invoices.reindex(orders.index), orders, atol=0.001)


def test_cash_changes_equal_flows(tables):
    positions = tables["cash_positions"]
    payments = tables["payments"]
    for currency, frame in positions.groupby("currency"):
        frame = frame.set_index("date")
        flows = (
            payments[payments["currency"] == currency]
            .pivot_table(index="date", columns="direction", values="amount_original", aggfunc="sum")
            .reindex(frame.index)
            .fillna(0)
        )
        change = frame["amount_original"].diff()
        assert np.allclose(change[1:], (flows["in"] - flows["out"])[1:], atol=0.01), currency
        assert np.allclose(
            frame["amount_original"] - frame["opening_amount_original"],
            flows["in"] - flows["out"],
            atol=0.01,
        )
    # Consolidé en USD : la réévaluation du CDF est isolée dans sa propre colonne.
    daily = positions.groupby("date")[
        ["amount_usd", "inflows_usd", "outflows_usd", "fx_revaluation_usd"]
    ].sum()
    explained = daily["inflows_usd"] - daily["outflows_usd"] + daily["fx_revaluation_usd"]
    assert np.allclose(daily["amount_usd"].diff()[1:], explained[1:], atol=0.01)


def test_journal_entries_are_balanced(tables):
    lines = tables["entry_lines"]
    totals = lines.groupby("entry_id")[["debit_usd", "credit_usd"]].sum()
    assert np.allclose(totals["debit_usd"], totals["credit_usd"], atol=0.01)
    assert set(totals.index) == set(tables["journal_entries"]["entry_id"])
    classes = set(lines["account_code"].str[0])
    assert {"4", "5", "6", "7"} <= classes


def test_books_agree_with_operations(tables):
    lines = tables["entry_lines"]
    balance = lines.groupby("account_code")[["debit_usd", "credit_usd"]].sum()
    net = balance["debit_usd"] - balance["credit_usd"]
    stock_value = (
        tables["stock_movements"]["quantity"] * tables["stock_movements"]["unit_cost_usd"]
    ).sum()
    assert abs(net["311"] - stock_value) < 1
    assert abs(-net["701"] - tables["invoices"]["amount_usd"].sum()) < 1


def test_receivables_reconcile(tables):
    invoices = tables["invoices"].set_index("invoice_id")
    receipts = tables["payments"].query("category == 'customer_receipt'")
    paid = receipts.set_index("reference_id")
    written_off = tables["write_offs"].set_index("invoice_id")
    assert paid.index.is_unique and written_off.index.is_unique
    assert not set(paid.index) & set(written_off.index)
    assert set(paid.index) | set(written_off.index) <= set(invoices.index)
    # En devise d'origine, les encaissements ne dépassent jamais les factures.
    assert np.allclose(paid["amount_original"], invoices.loc[paid.index, "amount_original"])
    assert (paid["date"] >= invoices.loc[paid.index, "date"]).all()
    open_ids = invoices.index.difference(paid.index).difference(written_off.index)
    # Solde comptable du compte clients = factures ouvertes.
    lines = tables["entry_lines"].query("account_code == '411'")
    balance = lines["debit_usd"].sum() - lines["credit_usd"].sum()
    assert abs(balance - invoices.loc[open_ids, "amount_usd"].sum()) < 1


def test_overtime_only_above_capacity(tables):
    work = tables["workload_daily"]
    over = work[work["overtime_hours"] > 1e-9]
    assert len(over) > 0
    assert (over["hours_needed"] > over["capacity_hours"]).all()
    assert np.allclose(work["hours_needed"], work["processed_hours"] + work["backlog_hours"])
    assert (work["backlog_hours"] >= -1e-9).all()
    daily = (
        tables["timesheets"].groupby(["date", "site_id", "department_id"])["overtime_hours"].sum()
    )
    expected = work.set_index(["date", "site_id", "department_id"])["overtime_hours"]
    assert np.allclose(daily, expected.reindex(daily.index))


def test_timesheets_exclude_absences(tables):
    key = ["employee_id", "date"]
    shifts = len(tables["shifts"])
    assert shifts == len(tables["timesheets"]) + len(tables["absences"])
    assert tables["timesheets"].merge(tables["absences"], on=key, suffixes=("", "_a")).empty
    assert str(tables["timesheets"]["start_at"].dt.tz) == "UTC"


def test_monthly_payroll_matches_lines_and_books(tables):
    payroll = tables["payroll_lines"]
    signs = payroll["kind"].map({"earning": 1, "deduction": -1, "employer_charge": 0})
    net = (
        (payroll["amount_original"] * signs)
        .groupby([payroll["period"], payroll["employee_id"]])
        .sum()
    )
    paid = (
        tables["payments"]
        .query("category == 'payroll'")
        .set_index(["reference_id", "counterparty_id"])["amount_original"]
    )
    assert np.allclose(net, paid.reindex(net.index), atol=0.01)
    assert payroll["period"].nunique() == 36

    gross = payroll.query("kind == 'earning'").groupby("period")["amount_usd"].sum()
    lines = tables["entry_lines"].query("account_code == '661'")
    booked = lines.groupby(lines["date"].dt.strftime("%Y-%m"))["debit_usd"].sum()
    assert np.allclose(gross, booked.reindex(gross.index), atol=0.01)


def test_overtime_is_paid(tables):
    worked = tables["timesheets"]["overtime_hours"].sum()
    paid = tables["payroll_lines"].query("line_type == 'gross_overtime'")["hours"].sum()
    assert np.isclose(worked, paid)
