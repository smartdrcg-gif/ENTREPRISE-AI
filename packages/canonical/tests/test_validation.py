import pandas as pd
import pytest
from ea_canonical.entities import ENTITIES
from ea_canonical.validation import CanonicalValidationError, validate_dataset, validate_table

TENANT = "SIM-0001"


def _broken(canonical, table, column, value):
    frame = canonical[table].copy()
    frame.loc[frame.index[0], column] = value
    return canonical | {table: frame}


def _errors(tables) -> str:
    with pytest.raises(CanonicalValidationError) as caught:
        validate_dataset(tables, TENANT)
    return str(caught.value)


def test_simulation_is_canonical(canonical):
    validate_dataset(canonical, TENANT)


def test_rows_also_pass_pydantic(canonical):
    """Les deux validations, dérivées des mêmes modèles, doivent s'accorder."""
    for name, frame in canonical.items():
        for row in frame.head(25).to_dict("records"):
            clean = {k: None if pd.isna(v) else v for k, v in row.items()}
            ENTITIES[name].model_validate(clean)


@pytest.mark.parametrize(
    ("table", "column", "value", "expected"),
    [
        ("invoice", "amount_usd", 1e9, "amount_usd = amount_original / fx_rate"),
        ("invoice", "currency", None, "currency"),
        ("sales_line", "quantity", -1, "quantity"),
        ("sales_line", "product_id", "PRD-9999", "product_id absent de product"),
        ("payment", "channel", "troc", "channel"),
        ("sales_order", "tenant_id", "AUTRE", "autre tenant"),
        ("absence", "date", pd.Timestamp("2023-01-02 10:00"), "type date"),
    ],
)
def test_corruption_is_detected(canonical, table, column, value, expected):
    assert expected in _errors(_broken(canonical, table, column, value))


def test_missing_and_extra_columns(canonical):
    frame = canonical["invoice"]
    assert validate_table("invoice", frame.drop(columns="currency"))
    assert validate_table("invoice", frame.assign(extra=1))


def test_empty_table_needs_its_columns(canonical):
    empty = canonical["invoice"].head(0)
    assert validate_table("invoice", empty) == []
    assert validate_table("invoice", empty.drop(columns="currency"))


def test_wrong_type_is_not_coerced(canonical):
    frame = canonical["sales_line"].copy()
    frame["quantity"] = frame["quantity"].astype(str)
    assert "type integer" in str(validate_table("sales_line", frame)[0])


def test_duplicate_key(canonical):
    frame = canonical["invoice"]
    doubled = pd.concat([frame, frame.head(1)], ignore_index=True)
    assert validate_table("invoice", doubled)


def test_unbalanced_entry(canonical):
    lines = canonical["entry_line"].copy()
    row = lines.index[lines["debit_usd"] > 0][0]
    lines.loc[row, ["debit_usd", "amount_usd", "amount_original"]] = 12345.0
    lines.loc[row, "currency"] = "USD"
    lines.loc[row, "fx_rate"] = 1.0
    assert "déséquilibrée" in _errors(canonical | {"entry_line": lines})


def test_unknown_table(canonical):
    assert "inconnue" in _errors(canonical | {"mystere": canonical["company"]})
