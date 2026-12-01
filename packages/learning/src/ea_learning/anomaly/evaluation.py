"""Mesure sur les anomalies étiquetées du simulateur.

Seul ce module lit la vérité terrain, et uniquement pour noter des alertes déjà
produites : elle n'intervient dans aucun signal ni aucun seuil.
"""

from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from .config import AnomalyConfig

FAMILY_OF = {
    "expense_fraud": "expense",
    "machine_or_system_outage": "site_activity",
    "abnormal_absenteeism": "absence",
    "stock_error": "stock",
    "supplier_delay": "supplier",
    "customer_churn": "churn",
}


def load_truth(tenant_dir: str | Path) -> pd.DataFrame:
    path = Path(tenant_dir) / "ground_truth" / "ground_truth_anomalies.parquet"
    frame = pq.read_table(path).to_pandas(date_as_object=False)
    for column in ("start_date", "end_date"):
        frame[column] = frame[column].astype("datetime64[ns]")
    return frame.assign(family=frame["type"].map(FAMILY_OF))


def match(alerts: pd.DataFrame, truth: pd.DataFrame, config: AnomalyConfig) -> pd.DataFrame:
    """Couples (alerte, anomalie) : même famille, même entité, périodes compatibles."""
    pairs = alerts.merge(truth, on=["family", "entity_id"], suffixes=("", "_true"))
    if pairs.empty:
        return pairs
    tolerance = pd.to_timedelta(
        pairs["family"].map(lambda f: config.families[f].tolerance_days), "D"
    )
    overlaps = (pairs["end_date"] >= pairs["start_date_true"]) & (
        pairs["start_date"] <= pairs["end_date_true"] + tolerance
    )
    return pairs[overlaps]


def evaluate(
    alerts: pd.DataFrame, truth: pd.DataFrame, config: AnomalyConfig, first_alert: pd.Timestamp
) -> pd.DataFrame:
    """Précision, rappel, F1 et délai de détection par famille.

    Seules comptent les anomalies commencées après la période d'observation initiale.
    """
    scored = truth[truth["start_date"] >= first_alert]
    # Une alerte sur une anomalie antérieure n'est pas une fausse alerte : on l'écarte.
    early = match(alerts, truth[truth["start_date"] < first_alert], config)
    judged = alerts[~alerts["alert_id"].isin(early.get("alert_id", []))]
    pairs = match(judged, scored, config)
    rows = []
    for family in config.families:
        mine = judged[judged["family"] == family]
        expected = scored[scored["family"] == family]
        found = pairs[pairs["family"] == family]
        correct = found["alert_id"].nunique() if len(found) else 0
        detected = found["anomaly_id"].nunique() if len(found) else 0
        delay = float("nan")
        if detected:
            first = found.groupby("anomaly_id")[["start_date", "start_date_true"]].min()
            gap = (first["start_date"] - first["start_date_true"]).dt.days.clip(lower=0)
            delay = float(gap.median())
        rows.append(
            {
                "family": family,
                "anomalies": len(expected),
                "detected": detected,
                "alerts": len(mine),
                "correct_alerts": correct,
                "median_delay_days": delay,
            }
        )
    return add_scores(pd.DataFrame(rows))


def add_scores(counts: pd.DataFrame) -> pd.DataFrame:
    """Ajoute précision, rappel et F1 à des décomptes (éventuellement cumulés)."""
    precision = counts["correct_alerts"] / counts["alerts"].where(counts["alerts"] > 0)
    recall = counts["detected"] / counts["anomalies"].where(counts["anomalies"] > 0)
    f1 = 2 * precision * recall / (precision + recall).where(precision + recall > 0)
    f1 = f1.mask((recall == 0) | ((counts["alerts"] == 0) & (counts["anomalies"] > 0)), 0.0)
    return counts.assign(precision=precision, recall=recall, f1=f1)
