"""Regroupement des signaux en alertes, gravité et incidents."""

import numpy as np
import pandas as pd

from ..source import Source
from .config import AnomalyConfig

COLUMNS = (
    "alert_id", "incident_id", "family", "method", "entity_id", "site_id", "start_date",
    "end_date", "days_flagged", "peak_level", "impact_usd", "severity", "severity_label",
    "message",
)  # fmt: skip

# Comment additionner l'impact des jours d'une même alerte.
_IMPACT = {
    "expense": "sum",
    "site_activity": "sum",
    "absence": "sum",
    "stock": "sum",
    "supplier": "max",  # les mêmes commandes sont en retard d'un jour à l'autre
    "churn": "max",  # chiffre d'affaires mensuel menacé
}


def _message(family: str, entity: str, peak: pd.Series, days: int) -> str:
    observed, expected = peak["observed"], peak["expected"]
    if family == "expense":
        what = "Dépenses cumulées sur 14 jours" if peak["basis"] == "cumul" else "Dépense isolée"
        text = (
            f"{what} inhabituelle(s) sur {entity} : {observed:.0f} USD, "
            f"contre {expected:.0f} USD d'ordinaire"
        )
    elif family == "site_activity":
        text = (
            f"Activité dégradée sur {entity} : {observed:.0f} unités vendues le jour le plus "
            f"atypique, {expected:.0f} attendues (ou travail en attente en hausse)"
        )
    elif family == "absence":
        text = (
            f"Absences élevées dans l'équipe {entity} : {observed:.0%} sur cinq jours, "
            f"contre {expected:.0%} d'ordinaire"
        )
    elif family == "stock":
        text = f"Manquant d'inventaire sur {entity} : {observed:.0f} unités"
    elif family == "supplier":
        text = (
            f"Retard chez {entity} : une commande attend depuis {observed:.0f} jours, "
            f"contre {expected:.0f} d'ordinaire"
        )
    else:
        text = (
            f"Client {entity} silencieux depuis {observed:.0f} jours d'ouverture, alors qu'il "
            f"achetait environ tous les {expected:.0f} jours"
        )
    return f"{text} ({days} jour(s) signalé(s)). À examiner."


def _episodes(flagged: pd.DataFrame, gap: int) -> pd.Series:
    """Numéro d'épisode par entité : un silence client, ou des jours rapprochés."""
    if "episode" in flagged:
        return flagged["episode"]
    previous = flagged.groupby("entity_id")["date"].diff()
    new = previous.isna() | (previous > pd.Timedelta(days=gap))
    return new.cumsum()


def group_alerts(flagged: pd.DataFrame, family: str, config: AnomalyConfig) -> pd.DataFrame:
    """Une alerte par entité et par épisode."""
    if flagged.empty:
        return pd.DataFrame(columns=list(COLUMNS[2:]))
    flagged = flagged.sort_values(["entity_id", "date"], kind="stable")
    episodes = _episodes(flagged, config.families[family].merge_gap_days)
    rows = []
    for (entity, _), group in flagged.groupby(["entity_id", episodes], sort=True):
        peak = group.loc[group["level"].idxmax()]
        rows.append(
            {
                "family": family,
                "method": peak["method"],
                "entity_id": entity,
                "site_id": peak["site_id"],
                "start_date": group["date"].min(),
                "end_date": group["date"].max(),
                "days_flagged": len(group),
                "peak_level": float(peak["level"]),
                "impact_usd": float(group["impact_usd"].agg(_IMPACT[family])),
                "message": _message(family, entity, peak, len(group)),
            }
        )
    return pd.DataFrame(rows)


def _daily_revenue(source: Source) -> pd.Series:
    """Ventes journalières moyennes connues à chaque date (90 jours glissants)."""
    totals = source["sales_line"].groupby("date")["amount_usd"].sum()
    totals = totals.reindex(source.days, fill_value=0)
    return totals.rolling(90, min_periods=1).mean()


def score_severity(alerts: pd.DataFrame, source: Source, config: AnomalyConfig) -> pd.DataFrame:
    """Gravité de 0 à 100 : force de l'écart et impact rapporté à l'activité."""
    if alerts.empty:
        return alerts.assign(severity=[], severity_label=[])
    settings = config.severity
    # La force vaut 1 quand l'écart atteint sept fois le seuil.
    strength = np.clip(np.log2(1 + alerts["peak_level"].astype(float)) / 3, 0, 1)
    revenue = alerts["start_date"].map(_daily_revenue(source))
    reference = np.maximum(revenue * settings.impact_reference_days, 1)
    impact = np.clip(alerts["impact_usd"] / reference, 0, 1)
    weight = settings.weight_strength
    severity = (100 * (weight * strength + (1 - weight) * impact)).round().astype(int)
    label = np.select(
        [severity >= settings.high, severity >= settings.medium], ["élevée", "moyenne"], "faible"
    )
    return alerts.assign(severity=severity, severity_label=label)


def link_incidents(alerts: pd.DataFrame) -> pd.DataFrame:
    """Réunit les alertes d'un même site dont les périodes se chevauchent."""
    alerts = alerts.sort_values(["start_date", "family", "entity_id"], kind="stable")
    incident: list[int] = []
    open_by_site: dict[str, tuple[int, pd.Timestamp]] = {}
    count = 0
    for row in alerts.itertuples():
        site = row.site_id
        current = open_by_site.get(site) if isinstance(site, str) else None
        if current and row.start_date <= current[1] + pd.Timedelta(days=1):
            number, end = current[0], max(current[1], row.end_date)
        else:
            count += 1
            number, end = count, row.end_date
        if isinstance(site, str):
            open_by_site[site] = (number, end)
        incident.append(number)
    return alerts.assign(incident_id=[f"INC-{n:05d}" for n in incident])


def build_alerts(parts: list[pd.DataFrame], source: Source, config: AnomalyConfig) -> pd.DataFrame:
    filled = [p for p in parts if not p.empty]
    if not filled:
        return pd.DataFrame(columns=list(COLUMNS))
    alerts = pd.concat(filled, ignore_index=True)
    alerts = link_incidents(score_severity(alerts, source, config))
    alerts = alerts.reset_index(drop=True)
    alerts["alert_id"] = [f"ALT-{i:05d}" for i in range(1, len(alerts) + 1)]
    return alerts[list(COLUMNS)]
