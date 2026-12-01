"""Colonnes des tables de faits : une table vide garde ainsi sa structure."""

import pandas as pd

from .world import Recorder

_MONEY = "amount_original currency fx_rate amount_usd"

COLUMNS = {
    "sales_orders": f"order_id date site_id customer_id {_MONEY}",
    "sales_lines": "order_id line_no date site_id product_id quantity unit_price_original "
    + _MONEY,
    "lost_sales": "date site_id product_id demand_quantity lost_quantity reason",
    "stock_movements": "movement_id date site_id product_id movement_type quantity "
    "unit_cost_usd reference_id",
    "inventory_counts": "count_id date site_id product_id theoretical_quantity "
    "counted_quantity difference",
    "purchase_orders": "purchase_order_id date supplier_id site_id line_count total_quantity "
    f"expected_date lead_time_days {_MONEY}",
    "purchase_lines": f"purchase_order_id line_no product_id quantity {_MONEY}",
    "goods_receipts": "receipt_id purchase_order_id date supplier_id site_id product_id "
    f"quantity {_MONEY}",
    "shifts": "employee_id date site_id department_id planned_start_at planned_end_at",
    "timesheets": "employee_id date site_id department_id start_at end_at regular_hours "
    "overtime_hours",
    "absences": "employee_id date reason",
    "workload_daily": "date site_id department_id units_sold new_hours backlog_in_hours "
    "hours_needed scheduled_employees present_employees capacity_hours overtime_hours "
    "processed_hours backlog_hours",
    "payroll_lines": f"period date employee_id department_id line_type kind hours {_MONEY}",
    "invoices": f"invoice_id order_id date customer_id {_MONEY}",
    "write_offs": f"invoice_id date customer_id {_MONEY}",
    "payments": "payment_id date direction category channel reference_id counterparty_id "
    f"cost_center {_MONEY}",
    "cash_positions": "date currency opening_amount_original inflows_amount_original "
    "outflows_amount_original amount_original fx_rate amount_usd inflows_usd outflows_usd "
    "fx_revaluation_usd",
    "journal_entries": "entry_id date journal reference label",
    "entry_lines": "entry_id line_no date account_code account_label debit_usd credit_usd "
    + _MONEY,
    "ground_truth_anomalies": "anomaly_id type start_date end_date entity_type entity_id "
    "magnitude description",
}

# Colonnes entières pouvant être vides.
NULLABLE_INTEGERS = {"purchase_orders": ["lead_time_days"]}


def to_frames(records: Recorder) -> dict[str, pd.DataFrame]:
    frames = {}
    for name, spec in COLUMNS.items():
        columns = spec.split()
        data = records.tables.get(name, {})
        unknown = set(data) - set(columns)
        if unknown:
            raise ValueError(f"colonnes non déclarées dans {name} : {sorted(unknown)}")
        frame = pd.DataFrame({column: data.get(column, []) for column in columns})
        for column in NULLABLE_INTEGERS.get(name, []):
            frame[column] = frame[column].astype("Int64")
        frames[name] = frame
    return frames
