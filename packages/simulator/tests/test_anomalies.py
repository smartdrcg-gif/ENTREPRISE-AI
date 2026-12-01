"""Chaque anomalie est étiquetée et laisse une trace mesurable.

Les effets sont mesurés contre un jumeau sans anomalies (même graine).
"""

import pandas as pd
import pytest
from ea_sim.engine import simulate
from sim_helpers import with_changes


@pytest.fixture(scope="module")
def clean(base_config):
    counts = dict.fromkeys(base_config.anomalies.model_dump(), 0)
    return simulate(with_changes(base_config, anomalies=counts)).tables


def _truth(tables, kind):
    return list(tables["ground_truth_anomalies"].query("type == @kind").itertuples())


def _window(frame, anomaly):
    return frame[frame["date"].between(anomaly.start_date, anomaly.end_date)]


def test_counts_match_configuration(tables, base_config):
    found = tables["ground_truth_anomalies"]["type"].value_counts().to_dict()
    assert found == base_config.anomalies.model_dump()
    assert tables["ground_truth_anomalies"]["anomaly_id"].is_unique


def test_no_anomaly_when_disabled(clean):
    assert clean["ground_truth_anomalies"].empty


def test_expense_fraud(tables, clean):
    for anomaly in _truth(tables, "expense_fraud"):

        def spent(source, a=anomaly):
            rows = _window(source["payments"], a)
            rows = rows.query("category == 'operating_expense' and cost_center == @a.entity_id")
            return rows["amount_usd"].sum()

        assert anomaly.magnitude > 0
        assert spent(tables) - spent(clean) == pytest.approx(anomaly.magnitude, abs=0.01)


def test_outage_creates_lost_sales_and_backlog(tables, clean):
    for anomaly in _truth(tables, "machine_or_system_outage"):

        def measure(source, a=anomaly):
            lost = _window(source["lost_sales"], a)
            lost = lost.query("site_id == @a.entity_id and reason == 'capacity'")
            work = _window(source["workload_daily"], a).query("site_id == @a.entity_id")
            return lost["lost_quantity"].sum(), work["backlog_hours"].sum()

        lost, backlog = measure(tables)
        assert lost > 0
        assert backlog > measure(clean)[1]


def test_abnormal_absenteeism(tables, clean):
    for anomaly in _truth(tables, "abnormal_absenteeism"):
        site, department = anomaly.entity_id.split("/")

        def absences(source, a=anomaly, site=site, department=department):
            staff = source["employees"].query("site_id == @site and department_id == @department")[
                "employee_id"
            ]
            return _window(source["absences"], a)["employee_id"].isin(staff).sum()

        assert absences(tables) > absences(clean)


def test_stock_error(tables):
    counts = tables["inventory_counts"]
    for anomaly in _truth(tables, "stock_error"):
        site, product = anomaly.entity_id.split("/")
        rows = counts.query("site_id == @site and product_id == @product")
        rows = rows[rows["date"] == anomaly.start_date]
        assert (rows["difference"] == -anomaly.magnitude).any()
        assert anomaly.magnitude >= 1


def test_supplier_delay(tables):
    orders = tables["purchase_orders"].dropna(subset=["lead_time_days"])
    for anomaly in _truth(tables, "supplier_delay"):
        mine = orders[orders["supplier_id"] == anomaly.entity_id]
        inside = _window(mine, anomaly)
        outside = mine.drop(inside.index)
        assert len(inside) > 0
        assert inside["lead_time_days"].mean() > 1.8 * outside["lead_time_days"].mean()


def test_customer_churn(tables):
    orders = tables["sales_orders"]
    for anomaly in _truth(tables, "customer_churn"):
        mine = orders[orders["customer_id"] == anomaly.entity_id]
        assert (mine["date"] < anomaly.start_date).sum() > 0
        assert (mine["date"] >= pd.Timestamp(anomaly.start_date)).sum() == 0
