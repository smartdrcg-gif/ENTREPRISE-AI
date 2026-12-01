import numpy as np
import pyarrow.parquet as pq
import pytest
from ea_canonical.entities import ENTITIES
from ea_canonical.types import arrow_schema
from ea_canonical.validation import CanonicalValidationError, validate_dataset
from ea_canonical.zones import DataLake


def test_round_trip_stays_valid(lake, canonical):
    assert lake.canonical_tables() == sorted(canonical)
    tables = {name: lake.read_canonical(name) for name in lake.canonical_tables()}
    validate_dataset(tables, lake.tenant_id)
    for name, frame in tables.items():
        assert len(frame) == len(canonical[name]), name


def test_parquet_schema_comes_from_models(lake):
    for name in lake.canonical_tables():
        schema = pq.read_schema(lake.canonical / f"{name}.parquet")
        expected = arrow_schema(ENTITIES[name])
        assert schema.names == expected.names, name
        assert schema.types == expected.types, name


def test_invalid_data_is_not_published(tmp_path, canonical):
    lake = DataLake(tmp_path, "SIM-0001")
    lake.publish_canonical(canonical)
    before = (lake.canonical / "invoice.parquet").read_bytes()
    bad = canonical["invoice"].assign(amount_usd=-1.0)
    with pytest.raises(CanonicalValidationError):
        lake.publish_canonical(canonical | {"invoice": bad})
    assert (lake.canonical / "invoice.parquet").read_bytes() == before
    assert sorted(p.name for p in lake.path.iterdir()) == ["canonical"]


def test_another_tenant_cannot_publish_here(tmp_path, canonical):
    with pytest.raises(CanonicalValidationError):
        DataLake(tmp_path, "AUTRE").publish_canonical(canonical)


def test_raw_batches_are_immutable(tmp_path):
    lake = DataLake(tmp_path, "T-1")
    folder = lake.write_raw("excel", "2024-01-01", {"ventes.csv": b"a;b\n"})
    assert (folder / "ventes.csv").read_bytes() == b"a;b\n"
    with pytest.raises(FileExistsError):
        lake.write_raw("excel", "2024-01-01", {"ventes.csv": b"autre"})


@pytest.mark.parametrize("name", ["..", "../x", "a/b", "a\\b", ""])
def test_paths_cannot_escape(tmp_path, name):
    with pytest.raises(ValueError):
        DataLake(tmp_path, name)
    with pytest.raises(ValueError):
        DataLake(tmp_path, "T-1").write_raw("excel", "lot", {name: b""})


def test_canonical_does_not_leak_ground_truth(lake):
    forbidden = {
        "popularity", "purchase_weight", "purchase_probability", "is_slow_payer",
        "lead_time_mean_days", "lead_time_days", "size_weight", "hours_per_unit",
        "fixed_hours_per_day", "lost_quantity", "demand_quantity",
    }  # fmt: skip
    for name in lake.canonical_tables():
        assert not forbidden & set(lake.read_canonical(name).columns), name
        assert "anomal" not in name and "lost" not in name
    assert (lake.path / "ground_truth" / "ground_truth_anomalies.parquet").exists()


def test_analytics_agree_with_canonical(lake):
    sales = lake.read_analytics("daily_sales")
    lines = lake.read_canonical("sales_line")
    n_days = len(lake.read_canonical("fx_rate"))
    n_sites = len(lake.read_canonical("site"))
    n_products = len(lake.read_canonical("product"))
    assert len(sales) == n_days * n_sites * n_products
    assert sales["quantity"].sum() == lines["quantity"].sum()
    assert np.isclose(sales["amount_usd"].sum(), lines["amount_usd"].sum())

    cash = lake.read_analytics("daily_cash")
    explained = cash["inflows_usd"] - cash["outflows_usd"] + cash["fx_revaluation_usd"]
    assert np.allclose(cash["closing_usd"].diff()[1:], explained[1:], atol=0.05)

    workload = lake.read_analytics("daily_workload")
    assert len(workload) == len(lake.read_canonical("workload_day"))


def test_purchase_lines_match_orders_and_receipts(lake):
    orders = lake.read_canonical("purchase_order").set_index("purchase_order_id")
    lines = lake.read_canonical("purchase_line")
    totals = lines.groupby("purchase_order_id")["amount_original"].sum()
    assert np.allclose(totals.reindex(orders.index), orders["amount_original"], atol=0.01)
    key = ["purchase_order_id", "product_id"]
    ordered = lines.set_index(key)["quantity"]
    received = lake.read_canonical("goods_receipt").set_index(key)["quantity"]
    assert (ordered.reindex(received.index) == received).all()
