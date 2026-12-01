from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from ea_learning.anomaly.alerts import group_alerts, link_incidents, score_severity
from ea_learning.anomaly.config import AnomalyConfig, load_config
from ea_learning.anomaly.detectors import METHODS, detect
from ea_learning.anomaly.evaluation import add_scores, evaluate, load_truth
from ea_learning.anomaly.pipeline import detect_tenant, run
from ea_learning.anomaly.signals import build_signals
from ea_learning.cli import main

ROOT = Path(__file__).resolve().parents[3]
DAY = pd.Timestamp("2023-09-01")


@pytest.fixture(scope="module")
def settings() -> AnomalyConfig:
    return load_config(ROOT / "configs" / "anomaly.yaml")


@pytest.fixture(scope="module")
def signals(source, settings):
    return build_signals(source, settings)


def _flagged(days, entity="E", site=None, level=2.0):
    return pd.DataFrame(
        {
            "date": [DAY + pd.Timedelta(days=d) for d in days],
            "entity_id": entity,
            "site_id": site,
            "method": "statistical",
            "level": level,
            "impact_usd": 10.0,
            "observed": 5.0,
            "expected": 1.0,
        }
    )


def test_every_family_must_be_configured(settings):
    data = settings.model_dump()
    del data["families"]["stock"]
    with pytest.raises(ValueError, match="familles attendues"):
        AnomalyConfig.model_validate(data)


def test_signals_do_not_depend_on_the_future(source, signals, settings):
    cut = source.days[400]
    truncated = build_signals(source.until(cut), settings)
    for family, frame in signals.items():
        past = frame[frame["date"] <= cut].reset_index(drop=True)
        assert len(past), family
        pd.testing.assert_frame_equal(
            truncated[family], past, check_dtype=False, rtol=1e-9, obj=family
        )


@pytest.mark.parametrize("method", METHODS)
def test_detection_is_causal_and_waits_for_history(source, signals, settings, method):
    cut = source.days[400]
    truncated = build_signals(source.until(cut), settings)
    for family in ("expense", "absence"):
        full = detect(signals[family], family, method, settings)
        early = detect(truncated[family], family, method, settings)
        assert (full["date"] >= source.days[settings.warmup_days]).all()
        assert list(early["date"]) == list(full.loc[full["date"] <= cut, "date"])


def test_signals_are_finite(signals):
    for family, frame in signals.items():
        assert np.isfinite(frame["score"].astype(float)).all(), family
        assert (frame["impact_usd"] >= 0).all(), family


def test_close_days_are_grouped(settings):
    alerts = group_alerts(_flagged([0, 1, 2, 30, 31]), "absence", settings)
    assert list(alerts["days_flagged"]) == [3, 2]
    assert alerts["impact_usd"].tolist() == [30, 20]
    assert "À examiner" in alerts["message"].iloc[0]


def test_overlapping_alerts_of_a_site_form_one_incident(settings):
    parts = [
        group_alerts(_flagged([0, 1, 2], "T1", "SIT-1"), "absence", settings),
        group_alerts(_flagged([2, 3], "SIT-1", "SIT-1"), "site_activity", settings),
        group_alerts(_flagged([2], "T2", "SIT-2"), "absence", settings),
        group_alerts(_flagged([40], "T1", "SIT-1"), "absence", settings),
    ]
    linked = link_incidents(pd.concat(parts, ignore_index=True))
    groups = linked.groupby("incident_id").size().sort_values().tolist()
    assert groups == [1, 1, 2]


def test_severity_grows_with_strength_and_impact(source, settings):
    base = {"start_date": DAY, "peak_level": 1.0, "impact_usd": 0.0}
    alerts = pd.DataFrame(
        [base, base | {"peak_level": 5.0}, base | {"peak_level": 5.0, "impact_usd": 1e9}]
    )
    scored = score_severity(alerts, source, settings)
    assert scored["severity"].is_monotonic_increasing
    assert scored["severity"].between(0, 100).all()
    assert scored["severity_label"].iloc[-1] == "élevée"


def test_precision_and_recall(settings):
    truth = pd.DataFrame(
        {
            "anomaly_id": ["A1", "A2", "A0"],
            "family": "absence",
            "entity_id": ["T1", "T2", "T3"],
            "start_date": [DAY, DAY, pd.Timestamp("2023-01-10")],
            "end_date": [DAY + pd.Timedelta(days=5)] * 2 + [pd.Timestamp("2023-01-20")],
        }
    )
    alerts = pd.DataFrame(
        {
            "alert_id": ["a", "b", "c"],
            "family": "absence",
            "entity_id": ["T1", "T9", "T3"],
            "start_date": [DAY + pd.Timedelta(days=2), DAY, pd.Timestamp("2023-01-12")],
            "end_date": [DAY + pd.Timedelta(days=3), DAY, pd.Timestamp("2023-01-13")],
        }
    )
    result = evaluate(alerts, truth, settings, pd.Timestamp(date(2023, 7, 1)))
    row = result.set_index("family").loc["absence"]
    # L'anomalie antérieure à la surveillance et son alerte sont écartées.
    assert (row["anomalies"], row["detected"], row["alerts"]) == (2, 1, 2)
    assert row["precision"] == 0.5 and row["recall"] == 0.5
    assert row["median_delay_days"] == 2


def test_scores_without_any_alert():
    counts = pd.DataFrame({"anomalies": [2], "detected": [0], "alerts": [0], "correct_alerts": [0]})
    row = add_scores(counts).iloc[0]
    assert pd.isna(row["precision"]) and row["recall"] == 0 and row["f1"] == 0


def test_detection_never_needs_the_ground_truth(source, settings, tenant_dir):
    blind = run(source, settings)
    scored = run(source, settings, load_truth(tenant_dir))
    assert blind.results is None
    pd.testing.assert_frame_equal(blind.alerts, scored.alerts)


def test_injected_stock_errors_are_found(source, settings, tenant_dir):
    results = run(source, settings, load_truth(tenant_dir)).results["statistical"]
    totals = results[["anomalies", "detected"]].sum()
    assert totals["detected"] > 0 and totals["detected"] <= totals["anomalies"]


def test_outputs_and_cli(tenant_dir, settings, tmp_path, capsys):
    report = tmp_path / "anomalies.md"
    detection = detect_tenant(tenant_dir, settings, tmp_path, report)
    table = pq.read_table(tmp_path / "SIM-0001" / "alerts.parquet").to_pandas()
    assert len(table) == len(detection.alerts) > 0
    assert table["alert_id"].is_unique and (table["tenant_id"] == "SIM-0001").all()
    text = report.read_text(encoding="utf-8")
    assert "jamais une preuve" in text and "Évaluation" not in text

    code = main(["detect", "--data", str(tmp_path / "ABSENT"), "--config",
                 str(ROOT / "configs" / "anomaly.yaml")])  # fmt: skip
    assert code == 1 and "Erreur" in capsys.readouterr().err
