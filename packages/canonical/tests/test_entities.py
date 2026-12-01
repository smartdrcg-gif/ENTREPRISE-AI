from datetime import UTC, date, datetime, timedelta, timezone

import pytest
from ea_canonical.entities import ENTITIES, Account, Invoice, Timesheet
from pydantic import ValidationError

COMMON = {
    "tenant_id": "T-1",
    "source_system": "test",
    "source_record_id": "1",
    "schema_version": "1.0",
    "ingested_at": datetime(2024, 1, 1, tzinfo=UTC),
}
INVOICE = COMMON | {
    "invoice_id": "INV-1",
    "date": date(2024, 1, 1),
    "customer_id": "C-1",
    "amount_original": 270000.0,
    "currency": "CDF",
    "fx_rate": 2700.0,
    "amount_usd": 100.0,
}

SPEC_ENTITIES = """company site department cost_center account transaction budget cash_position
fx_rate journal journal_entry entry_line invoice customer sales_order sales_line price_list
employee contract skill employee_skill shift timesheet task absence payroll_line product
warehouse stock_movement inventory_count supplier purchase_order purchase_line goods_receipt
machine work_order operation downtime material_consumption project milestone project_task
payment kpi objective decision recommendation_feedback"""


def test_every_spec_entity_exists():
    assert set(SPEC_ENTITIES.split()) <= set(ENTITIES)


def test_every_entity_is_coherent():
    for name, model in ENTITIES.items():
        assert set(COMMON) <= set(model.model_fields), name
        assert set(model.key) <= set(model.model_fields), name
        for column, (target, target_column) in model.references.items():
            assert column in model.model_fields, (name, column)
            assert target_column in ENTITIES[target].model_fields, (name, target)


def test_valid_invoice():
    assert Invoice(**INVOICE).amount_usd == 100


@pytest.mark.parametrize(
    "change",
    [
        {"amount_usd": 101.0},
        {"currency": "USD"},
        {"fx_rate": 0},
        {"currency": "cdf"},
        {"amount_original": float("nan")},
        {"tenant_id": "../autre"},
        {"ingested_at": datetime(2024, 1, 1)},
        {"unexpected": 1},
    ],
)
def test_invalid_invoice_is_rejected(change):
    with pytest.raises(ValidationError):
        Invoice(**(INVOICE | change))


def test_amount_without_currency_is_rejected():
    data = dict(INVOICE)
    del data["currency"]
    with pytest.raises(ValidationError):
        Invoice(**data)


def test_timestamps_are_stored_in_utc():
    kinshasa = timezone(timedelta(hours=1))
    sheet = Timesheet(
        **COMMON,
        employee_id="E-1",
        date=date(2024, 1, 2),
        site_id="S-1",
        department_id="D-1",
        start_at=datetime(2024, 1, 2, 8, tzinfo=kinshasa),
        end_at=datetime(2024, 1, 2, 16, tzinfo=kinshasa),
        regular_hours=8,
        overtime_hours=0,
    )
    assert sheet.start_at.hour == 7
    assert sheet.start_at.utcoffset() == timedelta(0)


def test_account_class_follows_code():
    Account(**COMMON, account_code="701", label="Ventes", account_class=7)
    with pytest.raises(ValidationError):
        Account(**COMMON, account_code="701", label="Ventes", account_class=6)
