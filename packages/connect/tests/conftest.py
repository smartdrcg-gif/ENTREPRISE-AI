"""Un petit ERP fictif, en français, dans une base SQLite."""

import sqlite3
from pathlib import Path

import pytest

ERP = """
CREATE TABLE clients (id INTEGER PRIMARY KEY, nom TEXT NOT NULL, devise TEXT NOT NULL,
                      email TEXT);
CREATE TABLE fournisseurs (id INTEGER PRIMARY KEY, nom TEXT, devise TEXT);
CREATE TABLE factures (id INTEGER PRIMARY KEY, client_id INTEGER REFERENCES clients(id),
                       date DATE, montant NUMERIC, devise TEXT, taux_change NUMERIC);
CREATE TABLE sessions_web (id TEXT PRIMARY KEY, charge TEXT);
INSERT INTO clients VALUES (1, 'Alpha', 'USD', 'a@exemple.test'),
                           (2, 'Beta', 'CDF', 'b@exemple.test');
INSERT INTO factures VALUES
  (1, 1, '2024-01-10', 100, 'USD', 1),
  (2, 2, '2024-02-05', 270000, 'CDF', 2700),
  (3, 9, '2024-02-06', 50, 'USD', 1),
  (4, 2, '2024-02-07', 5000, 'CDF', NULL),
  (5, 1, NULL, 10, 'USD', 1);
"""


@pytest.fixture
def erp(tmp_path) -> Path:
    path = tmp_path / "erp.sqlite"
    with sqlite3.connect(path) as database:
        database.executescript(ERP)
    database.close()
    return path
