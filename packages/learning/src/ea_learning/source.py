"""Seule porte d'entrée des données : la zone canonique d'un tenant.

La vérité terrain du simulateur n'est jamais lue ici.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import pandas as pd
from ea_canonical.zones import DataLake

TABLES = (
    "fx_rate", "product", "site", "department", "warehouse", "supplier", "price_list",
    "sales_line", "stock_movement", "workload_day", "invoice", "write_off", "payment",
    "cash_position", "goods_receipt", "purchase_order", "inventory_count", "shift",
    "absence", "contract", "sales_order", "purchase_line",
)  # fmt: skip

# Tables sans colonne `date` : colonne qui dit quand la ligne devient connue.
_DATE_COLUMN = {"price_list": "valid_from"}


@dataclass(frozen=True)
class Source:
    tables: Mapping[str, pd.DataFrame]

    def __getitem__(self, name: str) -> pd.DataFrame:
        return self.tables[name]

    @property
    def days(self) -> pd.DatetimeIndex:
        """Calendrier continu de la période couverte."""
        dates = self.tables["fx_rate"]["date"]
        return pd.date_range(dates.min(), dates.max(), freq="D")

    def until(self, last_day: pd.Timestamp) -> "Source":
        """Les données telles qu'elles étaient connues à la fin de `last_day`."""
        cut = {}
        for name, frame in self.tables.items():
            column = _DATE_COLUMN.get(name, "date")
            cut[name] = frame[frame[column] <= last_day] if column in frame else frame
        return Source(cut)


def load_source(lake: DataLake) -> Source:
    tables = {}
    for name in TABLES:
        frame = lake.read_canonical(name)
        for column in ("date", "valid_from", "expected_date"):
            if column in frame:
                frame[column] = frame[column].astype("datetime64[ns]")
        tables[name] = frame
    return Source(tables)
