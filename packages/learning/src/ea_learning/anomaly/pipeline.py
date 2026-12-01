"""Enchaînement : signaux, détection, alertes, puis évaluation facultative."""

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from ea_canonical.zones import DataLake

from ..source import Source, load_source
from .alerts import build_alerts, group_alerts
from .config import AnomalyConfig
from .detectors import METHODS, detect, forest_coverage
from .evaluation import evaluate, load_truth
from .report import render
from .signals import build_signals


@dataclass(frozen=True)
class Detection:
    alerts: pd.DataFrame  # méthode en service pour chaque famille
    first_alert: pd.Timestamp
    results: dict[str, pd.DataFrame] | None  # évaluation par méthode
    forest_coverage: dict[str, float]  # part de la période notée par la forêt


def alerts_for(
    source: Source, signals: dict[str, pd.DataFrame], methods: dict[str, str],
    config: AnomalyConfig,
) -> pd.DataFrame:  # fmt: skip
    parts = [
        group_alerts(detect(frame, family, methods[family], config), family, config)
        for family, frame in signals.items()
    ]
    return build_alerts(parts, source, config)


def run(source: Source, config: AnomalyConfig, truth: pd.DataFrame | None = None) -> Detection:
    signals = build_signals(source, config)
    served = {name: family.method for name, family in config.families.items()}
    alerts = alerts_for(source, signals, served, config)
    first_alert = source.days[0] + pd.Timedelta(days=config.warmup_days)
    results = None
    if truth is not None:
        results = {}
        for method in METHODS:
            compared = alerts_for(source, signals, dict.fromkeys(served, method), config)
            results[method] = evaluate(compared, truth, config, first_alert)
    coverage = {name: forest_coverage(frame, config) for name, frame in signals.items()}
    return Detection(alerts, first_alert, results, coverage)


def detect_tenant(
    data_dir: str | Path,
    config: AnomalyConfig,
    out_dir: str | Path,
    report_file: str | Path,
    with_evaluation: bool = False,
) -> Detection:
    data_dir = Path(data_dir).resolve()
    lake = DataLake(data_dir.parent, data_dir.name)
    metadata_file = data_dir / "metadata.json"
    metadata = (
        json.loads(metadata_file.read_text(encoding="utf-8")) if metadata_file.exists() else {}
    )
    source = load_source(lake)
    truth = load_truth(data_dir) if with_evaluation else None
    detection = run(source, config, truth)

    out = Path(out_dir) / lake.tenant_id
    out.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(
        detection.alerts.assign(tenant_id=lake.tenant_id), preserve_index=False
    )
    pq.write_table(table.replace_schema_metadata(None), out / "alerts.parquet")

    months = (source.days[-1] - detection.first_alert).days / 30.44
    served = {name: family.method for name, family in config.families.items()}
    text = render(
        lake.tenant_id,
        bool(metadata.get("synthetic", False)),
        detection.alerts,
        served,
        months,
        detection.results,
        detection.forest_coverage,
    )
    report = Path(report_file)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(text, encoding="utf-8", newline="\n")
    return detection
