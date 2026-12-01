import datetime as dt

import pandas as pd
import pytest
import sqlalchemy as sa
from ea_connect.base import BaseConnector, ConnectorError
from ea_connect.connectors import FileConnector, SqlConnector, laravel_connector
from ea_connect.connectors.sql import read_env


def _all(batches):
    return pd.concat(list(batches), ignore_index=True)


def test_contract_is_shared():
    for method in (
        "connect", "test_connection", "discover", "get_schema", "extract", "get_changes", "close",
    ):  # fmt: skip
        assert method in BaseConnector.__abstractmethods__
    assert issubclass(SqlConnector, BaseConnector) and issubclass(FileConnector, BaseConnector)


def test_sql_structure(erp):
    with SqlConnector(f"sqlite:///{erp}", "erp") as source:
        assert source.test_connection()
        rows = {o.name: o.rows for o in source.discover()}
        assert rows["factures"] == 5 and rows["clients"] == 2
        columns = {c.name: c for c in source.get_schema("factures")}
        assert columns["id"].primary_key and columns["montant"].type == "number"
        assert columns["date"].type == "date"
        assert columns["client_id"].references == "clients.id"


def test_sql_extraction_in_batches_and_changes(erp):
    with SqlConnector(f"sqlite:///{erp}", "erp") as source:
        batches = list(source.extract("factures", ["id", "montant"], batch_size=2))
        assert [len(b) for b in batches] == [2, 2, 1]
        assert list(batches[0].columns) == ["id", "montant"]
        recent = _all(source.get_changes("factures", "date", dt.date(2024, 2, 5)))
        assert recent["id"].tolist() == [3, 4]


def test_sql_is_read_only(erp):
    with SqlConnector(f"sqlite:///{erp}", "erp") as source:
        with pytest.raises(sa.exc.OperationalError, match="readonly"):
            with source.engine.begin() as connection:
                connection.execute(sa.text("DELETE FROM clients"))


def test_sql_refuses_unknown_names(erp):
    with SqlConnector(f"sqlite:///{erp}", "erp") as source:
        for call in (
            lambda: source.get_schema("factures; DROP TABLE clients"),
            lambda: source.extract("factures", ["1=1"]),
            lambda: source.get_changes("factures", "inconnue", 0),
        ):
            with pytest.raises(ConnectorError):
                call()


def test_missing_database_is_not_created(tmp_path):
    path = tmp_path / "absente.sqlite"
    source = SqlConnector(f"sqlite:///{path}", "erp")
    assert not source.test_connection() and not path.exists()


def test_laravel_env(tmp_path):
    env = tmp_path / ".env"
    env.write_text(
        "# commentaire\nDB_CONNECTION=pgsql\nDB_HOST=127.0.0.1\nDB_PORT=1\n"
        'DB_DATABASE=x\nDB_USERNAME=lecteur\nDB_PASSWORD="mot#secret=1"\n',
        encoding="utf-8",
    )
    assert read_env(env)["DB_PASSWORD"] == "mot#secret=1"
    source = laravel_connector(env, "erp")
    assert source.url.drivername == "postgresql+psycopg"
    assert "mot#secret" not in repr(source.url)
    # Aucun serveur sur ce port : l'erreur ne divulgue ni mot de passe ni compte.
    with pytest.raises(ConnectorError) as caught:
        source.connect()
    assert "secret" not in str(caught.value) and "lecteur" not in str(caught.value)
    env.write_text("DB_CONNECTION=mongodb\n", encoding="utf-8")
    with pytest.raises(ConnectorError, match="non prise en charge"):
        laravel_connector(env, "erp")


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "clients.csv").write_bytes("id;nom\n1;Société Générale\n".encode("cp1252"))
    (tmp_path / "produits.csv").write_text("id,prix\n1,2.5\n2,3\n", encoding="utf-8")
    sales = pd.DataFrame({"id": [1, 2], "date": pd.to_datetime(["2024-01-01", "2024-03-01"])})
    sales.to_excel(tmp_path / "ventes.xlsx", sheet_name="Ventes", index=False)
    (tmp_path / "notes.txt").write_text("ignoré", encoding="utf-8")
    return tmp_path


def test_files(folder):
    with FileConnector(folder, "excel") as source:
        names = [o.name for o in source.discover()]
        assert names == ["clients.csv", "produits.csv", "ventes.xlsx#Ventes"]
        assert _all(source.extract("clients.csv"))["nom"][0] == "Société Générale"
        kinds = {c.name: c.type for c in source.get_schema("ventes.xlsx#Ventes")}
        assert kinds == {"id": "integer", "date": "date"}
        changed = _all(source.get_changes("ventes.xlsx#Ventes", "date", pd.Timestamp("2024-02-01")))
        assert changed["id"].tolist() == [2]


@pytest.mark.parametrize("name", ["../clients.csv", "notes.txt", "absent.csv"])
def test_files_stay_in_their_folder(folder, name):
    with pytest.raises(ConnectorError, match="fichier inconnu"):
        FileConnector(folder, "excel").get_schema(name)
