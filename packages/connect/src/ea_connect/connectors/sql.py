"""Bases SQL en lecture seule : PostgreSQL, MySQL et SQLite.

Les requêtes sont construites à partir du schéma lu dans la base ; aucun SQL
libre n'est accepté. La session est ouverte en lecture seule. En production, le
compte utilisé doit en outre n'avoir que des droits de lecture.
"""

from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import sqlalchemy as sa
from sqlalchemy.exc import SQLAlchemyError

from ..base import BaseConnector, ColumnInfo, ConnectorError, ObjectInfo

DRIVERS = {"pgsql": "postgresql+psycopg", "mysql": "mysql+pymysql"}


def _kind(column_type: sa.types.TypeEngine) -> str:
    for kind, base in (
        ("boolean", sa.Boolean),
        ("integer", sa.Integer),
        ("number", sa.Numeric),
        ("timestamp", sa.DateTime),
        ("date", sa.Date),
        ("string", sa.String),
        ("string", sa.Uuid),
    ):
        if isinstance(column_type, base):
            return kind
    return "other"


class SqlConnector(BaseConnector):
    def __init__(self, url: sa.URL | str, source_system: str, schema: str | None = None) -> None:
        self.url = sa.make_url(url)
        self.source_system = source_system
        self.schema = schema
        self._engine: sa.Engine | None = None
        self._tables: dict[str, sa.Table] = {}

    # --- connexion ------------------------------------------------------------

    def connect(self) -> None:
        backend = self.url.get_backend_name()
        arguments: dict = {}
        try:
            if backend == "sqlite":
                path = Path(self.url.database or "").resolve()
                if not path.is_file():
                    raise ConnectorError(f"base SQLite introuvable : {path}")
                engine = sa.create_engine(f"sqlite:///file:{path.as_posix()}?mode=ro&uri=true")
            else:
                if backend == "postgresql":
                    arguments = {
                        "options": "-c default_transaction_read_only=on",
                        "connect_timeout": 10,
                    }
                elif backend == "mysql":
                    arguments = {
                        "init_command": "SET SESSION TRANSACTION READ ONLY",
                        "connect_timeout": 10,
                    }
                else:
                    raise ConnectorError(f"base non prise en charge : {backend}")
                engine = sa.create_engine(self.url, connect_args=arguments, hide_parameters=True)
            with engine.connect() as connection:
                connection.execute(sa.select(sa.literal(1)))
        except SQLAlchemyError as error:
            # Le message d'origine peut citer l'adresse ou le compte : il est omis.
            raise ConnectorError(
                f"connexion impossible à {backend} ({type(error).__name__}) : vérifier que le "
                "serveur est démarré et les identifiants"
            ) from None
        self._engine = engine

    def test_connection(self) -> bool:
        try:
            if self._engine is None:
                self.connect()
            with self._engine.connect() as connection:
                connection.execute(sa.select(sa.literal(1)))
        except (ConnectorError, SQLAlchemyError):
            return False
        return True

    def close(self) -> None:
        if self._engine is not None:
            self._engine.dispose()
            self._engine = None
        self._tables.clear()

    @property
    def engine(self) -> sa.Engine:
        if self._engine is None:
            raise ConnectorError("connecteur non connecté")
        return self._engine

    # --- structure ------------------------------------------------------------

    def _names(self) -> dict[str, str]:
        inspector = sa.inspect(self.engine)
        names = {n: "table" for n in inspector.get_table_names(schema=self.schema)}
        names |= {n: "view" for n in inspector.get_view_names(schema=self.schema)}
        return names

    def _table(self, name: str) -> sa.Table:
        if name not in self._tables:
            if name not in self._names():
                raise ConnectorError(f"table inconnue : {name}")
            self._tables[name] = sa.Table(
                name, sa.MetaData(), autoload_with=self.engine, schema=self.schema
            )
        return self._tables[name]

    def discover(self) -> list[ObjectInfo]:
        found = []
        for name, kind in sorted(self._names().items()):
            rows = None
            if kind == "table":
                table = self._table(name)
                with self.engine.connect() as connection:
                    rows = connection.execute(sa.select(sa.func.count()).select_from(table))
                    rows = int(rows.scalar_one())
            found.append(ObjectInfo(name, kind, rows))
        return found

    def get_schema(self, name: str) -> list[ColumnInfo]:
        table = self._table(name)
        columns = []
        for column in table.columns:
            target = next(iter(column.foreign_keys), None)
            columns.append(
                ColumnInfo(
                    column.name,
                    _kind(column.type),
                    bool(column.nullable),
                    column.primary_key,
                    target.target_fullname if target else None,
                )
            )
        return columns

    # --- données --------------------------------------------------------------

    def _select(self, name: str, columns: list[str] | None) -> sa.Select:
        table = self._table(name)
        unknown = set(columns or []) - set(table.columns.keys())
        if unknown:
            raise ConnectorError(f"colonnes inconnues dans {name} : {sorted(unknown)}")
        chosen = [table.columns[c] for c in columns] if columns else list(table.columns)
        order = list(table.primary_key.columns) or chosen[:1]
        return sa.select(*chosen).order_by(*order)

    def _read(self, query: sa.Select, batch_size: int) -> Iterator[pd.DataFrame]:
        try:
            with self.engine.connect().execution_options(stream_results=True) as connection:
                result = connection.execute(query)
                names = list(result.keys())
                while rows := result.fetchmany(batch_size):
                    yield pd.DataFrame(rows, columns=names)
        except SQLAlchemyError as error:
            raise ConnectorError(f"lecture impossible ({type(error).__name__})") from None

    def extract(
        self, name: str, columns: list[str] | None = None, batch_size: int = 50_000
    ) -> Iterator[pd.DataFrame]:
        return self._read(self._select(name, columns), batch_size)

    def get_changes(
        self, name: str, cursor_column: str, since: object, batch_size: int = 50_000
    ) -> Iterator[pd.DataFrame]:
        table = self._table(name)
        if cursor_column not in table.columns.keys():
            raise ConnectorError(f"colonne de suivi inconnue : {cursor_column}")
        query = self._select(name, None).where(table.columns[cursor_column] > since)
        return self._read(query, batch_size)


def read_env(path: str | Path) -> dict[str, str]:
    """Lit les variables d'un fichier .env sans les charger dans l'environnement."""
    values = {}
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            values[key.strip()] = value
    return values


def laravel_connector(env_file: str | Path, source_system: str) -> SqlConnector:
    """Réutilise la connexion d'une application Laravel ; le mot de passe reste en mémoire."""
    env = read_env(env_file)
    kind = env.get("DB_CONNECTION", "")
    if kind not in DRIVERS:
        raise ConnectorError(f"DB_CONNECTION non prise en charge : {kind or 'absente'}")
    url = sa.URL.create(
        DRIVERS[kind],
        username=env.get("DB_USERNAME") or None,
        password=env.get("DB_PASSWORD") or None,
        host=env.get("DB_HOST", "localhost"),
        port=int(env["DB_PORT"]) if env.get("DB_PORT") else None,
        database=env.get("DB_DATABASE"),
    )
    return SqlConnector(url, source_system, env.get("DB_SCHEMA") or None)
