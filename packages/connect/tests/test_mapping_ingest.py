import json
from datetime import date
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from ea_canonical.entities import ENTITIES
from ea_canonical.types import columns_of
from ea_canonical.validation import validate_dataset
from ea_canonical.zones import DataLake
from ea_connect.cli import main
from ea_connect.connectors import SqlConnector
from ea_connect.ingest import convert, ingest
from ea_connect.mapping import Mapping, approve, load_mapping, save_mapping
from ea_connect.suggest import normalize, suggest_mapping


def _mapping(**changes) -> Mapping:
    data = {
        "source_system": "erp",
        "entities": {
            "customer": {
                "object": "clients",
                "columns": {
                    "customer_id": {"source": "id"},
                    "name": {"source": "nom"},
                    "currency": {"source": "devise"},
                },
            },
            "invoice": {
                "object": "factures",
                "columns": {
                    "invoice_id": {"source": "id"},
                    "customer_id": {"source": "client_id"},
                    "date": {"source": "date"},
                    "amount_original": {"source": "montant"},
                    "currency": {"source": "devise"},
                    "fx_rate": {"source": "taux_change"},
                },
            },
        },
    }
    return Mapping.model_validate(data | changes)


APPROVED = {"status": "approved", "approved_by": "Testeur"}


def test_names_become_comparable():
    assert normalize("dateEmbauche") == normalize("date_embauche")
    assert normalize("companies") == ("company",) and normalize("Entries") == ("entry",)


def test_suggestion_from_structure(erp):
    with SqlConnector(f"sqlite:///{erp}", "erp") as source:
        mapping = suggest_mapping(source)
    assert mapping.status == "proposed"
    assert {"customer", "supplier", "invoice"} <= set(mapping.entities)
    invoice = mapping.entities["invoice"]
    assert invoice.object == "factures"
    found = {field: spec.source for field, spec in invoice.columns.items()}
    expected = {
        "invoice_id": "id",
        "customer_id": "client_id",
        "date": "date",
        "amount_original": "montant",
        "currency": "devise",
        "fx_rate": "taux_change",
    }
    assert expected.items() <= found.items()
    assert 0 < invoice.columns["date"].confidence <= 1
    assert "sessions_web" not in {e.object for e in mapping.entities.values()}


def test_versions_are_never_overwritten(tmp_path):
    first = save_mapping(_mapping(), tmp_path)
    second = save_mapping(_mapping(), tmp_path)
    assert (first.name, second.name) == ("v001.yaml", "v002.yaml")
    assert load_mapping(second).version == 2


def test_approval_creates_a_new_version(tmp_path):
    proposal = save_mapping(_mapping(), tmp_path)
    approved = load_mapping(approve(proposal, "A. Responsable", tmp_path))
    assert approved.version == 2 and approved.status == "approved"
    assert load_mapping(proposal).status == "proposed"
    with pytest.raises(ValueError, match="nom"):
        approve(proposal, "  ", tmp_path)


def test_incomplete_mapping_cannot_be_approved(tmp_path):
    data = _mapping().model_dump()
    del data["entities"]["customer"]["columns"]["name"]
    path = save_mapping(Mapping.model_validate(data), tmp_path)
    with pytest.raises(ValueError, match="customer : name"):
        approve(path, "Testeur", tmp_path)


@pytest.mark.parametrize(
    "change",
    [
        {"entities": {"licorne": {"object": "x", "columns": {}}}},
        {"entities": {"customer": {"object": "x", "columns": {"age": {"source": "a"}}}}},
        {"entities": {"customer": {"object": "x", "columns": {"name": {}}}}},
        {"status": "approved"},
    ],
)
def test_invalid_mapping(change):
    with pytest.raises(ValueError):
        _mapping(**change)


@pytest.mark.parametrize(
    ("entity", "field", "value", "expected"),
    [
        ("invoice", "amount_original", "1 234,50", 1234.5),
        ("invoice", "amount_original", "1.234,50", 1234.5),
        ("invoice", "amount_original", "1,234.50", 1234.5),
        ("invoice", "date", "03/04/2024", date(2024, 4, 3)),
        ("invoice", "date", "2024-04-03", date(2024, 4, 3)),
        # 23 h 30 UTC est déjà le lendemain à Kinshasa.
        ("invoice", "date", "2024-04-02T23:30:00+00:00", date(2024, 4, 3)),
        ("invoice", "customer_id", 7.0, "7"),
        ("site", "is_head_office", "Oui", True),
        ("invoice", "due_date", "", None),
    ],
)
def test_conversions(entity, field, value, expected):
    column = next(c for c in columns_of(ENTITIES[entity]) if c.name == field)
    assert convert(value, column, ZoneInfo("Africa/Kinshasa")) == expected


def test_only_approved_mapping_imports(erp, tmp_path):
    with SqlConnector(f"sqlite:///{erp}", "erp") as source:
        with pytest.raises(ValueError, match="approuvé"):
            ingest(source, _mapping(), DataLake(tmp_path, "T-1"))
    assert not (tmp_path / "T-1").exists()


def test_import_publishes_valid_rows_and_quarantines_the_rest(erp, tmp_path):
    lake = DataLake(tmp_path, "T-1")
    with SqlConnector(f"sqlite:///{erp}", "erp") as source:
        reports = {r.entity: r for r in ingest(source, _mapping(**APPROVED), lake)}
    for report in reports.values():
        assert report.read == report.published + report.quarantined + report.excluded
    assert reports["customer"].published == 2
    invoices = reports["invoice"]
    assert (invoices.published, invoices.quarantined) == (2, 3)

    tables = {n: lake.read_canonical(n) for n in lake.canonical_tables()}
    validate_dataset(tables, "T-1")
    published = tables["invoice"].set_index("invoice_id")
    assert published.loc["2", "amount_usd"] == pytest.approx(100.0)
    assert published.loc["2", "source_system"] == "erp"
    # Les colonnes non mappées (courriels) ne sont ni lues ni archivées.
    raw = pd.concat(pd.read_parquet(p) for p in lake.raw.rglob("*.parquet"))
    assert "email" not in raw.columns

    rejected = pd.read_parquet(lake.path / "quarantine" / "invoice.parquet")
    reasons = " | ".join(rejected["reason"])
    assert "absent de customer" in reasons  # client 9 inconnu
    assert "fx_rate" in reasons  # CDF sans taux : aucun taux supposé
    assert "date" in reasons
    assert all(json.loads(r) for r in rejected["record"])


def test_import_is_idempotent_and_protects_existing_data(erp, tmp_path):
    lake = DataLake(tmp_path, "T-1")
    mapping = _mapping(**APPROVED)
    with SqlConnector(f"sqlite:///{erp}", "erp") as source:
        first = ingest(source, mapping, lake)
        batches = sorted(lake.raw.rglob("*.parquet"))
        assert ingest(source, mapping, lake) == first
        assert sorted(lake.raw.rglob("*.parquet")) == batches
        smaller = mapping.model_copy(
            update={"entities": {"customer": mapping.entities["customer"]}}
        )
        with pytest.raises(ValueError, match="--replace"):
            ingest(source, smaller, lake)
        assert "invoice" in lake.canonical_tables()
        ingest(source, smaller, lake, replace=True)
        assert lake.canonical_tables() == ["customer"]


def test_value_map_and_filter(erp, tmp_path):
    data = _mapping(**APPROVED).model_dump()
    customer = data["entities"]["customer"]
    customer["columns"]["currency"] = {"source": "devise", "values": {"USD": "USD"}}
    data["entities"] = {"customer": customer}
    lake = DataLake(tmp_path, "T-1")
    with SqlConnector(f"sqlite:///{erp}", "erp") as source:
        report = ingest(source, Mapping.model_validate(data), lake)[0]
        assert report.quarantined == 1 and "sans correspondance" in str(report.reasons)
        data["entities"]["customer"]["where"] = {"devise": ["USD"]}
        report = ingest(source, Mapping.model_validate(data), lake)[0]
    assert (report.published, report.excluded, report.quarantined) == (1, 1, 0)


def test_cli_end_to_end(erp, tmp_path, capsys):
    url = f"sqlite:///{erp}"
    source = ["--url", url, "--source", "erp"]
    assert main(["discover", *source]) == 0
    mappings = str(tmp_path / "mappings")
    report = tmp_path / "analyse.md"
    assert main(["suggest", *source, "--mappings", mappings, "--report", str(report)]) == 0
    assert "aucune valeur" in report.read_text(encoding="utf-8")
    assert "a@exemple.test" not in report.read_text(encoding="utf-8")
    proposal = save_mapping(_mapping(), mappings)
    out = str(tmp_path / "tenants")
    load = ["import", *source, "--tenant", "T-1", "--out", out, "--mapping"]
    assert main([*load, str(proposal)]) == 1
    assert main(["approve", str(proposal), "--by", "Testeur", "--mappings", mappings]) == 0
    approved = sorted((tmp_path / "mappings" / "erp").glob("v*.yaml"))[-1]
    assert main([*load, str(approved)]) == 0
    assert "quarantaine" in capsys.readouterr().out


def test_password_on_command_line_is_refused(capsys):
    code = main(["discover", "--url", "postgresql+psycopg://u:p@localhost/x", "--source", "e"])
    assert code == 1 and "EA_SOURCE_PASSWORD" in capsys.readouterr().err
