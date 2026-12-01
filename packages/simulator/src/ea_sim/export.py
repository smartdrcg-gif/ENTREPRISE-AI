"""Export au format canonique (Parquet, CSV en option), vérité terrain et métadonnées."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from ea_canonical import SCHEMA_VERSION
from ea_canonical.analytics import build_analytics
from ea_canonical.zones import DataLake

from . import __version__
from .canonical_export import ground_truth, to_canonical
from .causal_graph import causal_graph
from .engine import SimulationResult


def _to_arrow(frame: pd.DataFrame) -> pa.Table:
    """Les jours (sans heure) deviennent des dates ; les horodatages restent en UTC."""
    table = pa.Table.from_pandas(frame, preserve_index=False)
    for index, field in enumerate(table.schema):
        if pa.types.is_timestamp(field.type) and field.type.tz is None:
            column = table.column(index).cast(pa.date32())
            table = table.set_column(index, pa.field(field.name, pa.date32()), column)
    # Sans les métadonnées pandas, qui décriraient encore l'ancien type.
    return table.replace_schema_metadata(None)


def _write_json(path: Path, content: dict) -> None:
    text = json.dumps(content, ensure_ascii=False, indent=2) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def export(result: SimulationResult, out_dir: str | Path, csv: bool = False) -> Path:
    """Écrit les zones canonical, analytics et ground_truth dans <out_dir>/<tenant_id>/."""
    config = result.config
    lake = DataLake(out_dir, config.tenant_id)
    tables = to_canonical(result)
    lake.publish_canonical(tables, csv=csv)
    lake.publish_analytics(build_analytics(lake))

    truth = lake.path / "ground_truth"
    truth.mkdir(parents=True, exist_ok=True)
    for name, frame in ground_truth(result).items():
        pq.write_table(_to_arrow(frame), truth / f"{name}.parquet")
        if csv:
            frame.to_csv(truth / f"{name}.csv", index=False, lineterminator="\n")
    _write_json(truth / "causal_graph.json", causal_graph(config))
    _write_json(
        lake.path / "metadata.json",
        {
            "synthetic": True,
            "simulator_version": __version__,
            "schema_version": SCHEMA_VERSION,
            "seed": config.seed,
            # Seul champ qui diffère entre deux exécutions identiques.
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "amount_convention": "fx_rate = unités de la devise pour 1 USD ; "
            "amount_usd = amount_original / fx_rate",
            "date_convention": "dates : jour local ; horodatages : UTC ; "
            "ingested_at simulé : lendemain du dernier jour",
            "tables": {name: len(frame) for name, frame in tables.items()},
            "config": config.model_dump(mode="json"),
        },
    )
    return lake.path
