"""Compte rendu lisible : alertes les plus graves et, si possible, leur évaluation."""

import pandas as pd

NAMES = {
    "expense": "Dépenses",
    "site_activity": "Activité des sites (pannes)",
    "absence": "Absentéisme",
    "stock": "Stocks",
    "supplier": "Retards fournisseurs",
    "churn": "Clients perdus",
}
METHOD_NAMES = {"statistical": "seuils statistiques", "isolation_forest": "Isolation Forest"}


def _percent(value: float) -> str:
    return "—" if pd.isna(value) else f"{100 * value:.0f} %"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def evaluation_table(results: dict[str, pd.DataFrame]) -> str:
    rows = []
    for family in next(iter(results.values()))["family"]:
        for method, frame in results.items():
            row = frame[frame["family"] == family].iloc[0]
            delay = row["median_delay_days"]
            rows.append(
                [
                    NAMES[family],
                    METHOD_NAMES[method],
                    f"{row['detected']}/{row['anomalies']}",
                    str(row["alerts"]),
                    _percent(row["precision"]),
                    _percent(row["recall"]),
                    _percent(row["f1"]),
                    "—" if pd.isna(delay) else f"{delay:.0f} j",
                ]
            )
    header = [
        "Famille", "Méthode", "Anomalies trouvées", "Alertes", "Précision", "Rappel", "F1",
        "Délai médian",
    ]  # fmt: skip
    return _table(header, rows)


def render(
    tenant: str,
    synthetic: bool,
    alerts: pd.DataFrame,
    served: dict[str, str],
    months: float,
    results: dict[str, pd.DataFrame] | None,
    forest_coverage: dict[str, float],
    top: int = 15,
) -> str:
    parts = [
        f"# Détection d'anomalies — {tenant}",
        "Une alerte est un signal à examiner, jamais une preuve de fraude ou de faute.",
    ]
    if synthetic:
        parts.append(
            "> **Données synthétiques.** Ces résultats ne disent rien de la performance chez "
            "un client réel."
        )
    counts = alerts["severity_label"].value_counts()
    summary = ", ".join(
        f"{counts.get(label, 0)} de gravité {label}" for label in ("élevée", "moyenne", "faible")
    )
    parts.append(
        f"{len(alerts)} alertes sur {months:.0f} mois surveillés (environ "
        f"{len(alerts) / max(months, 1):.0f} par mois) : {summary}."
    )
    parts.append(
        "Méthode en service : "
        + " ; ".join(f"{NAMES[f]} : {METHOD_NAMES[m]}" for f, m in served.items())
        + "."
    )
    ranked = alerts.sort_values(
        ["severity", "start_date", "alert_id"], ascending=[False, False, True]
    ).head(top)
    parts.append(f"## Les {len(ranked)} alertes les plus graves")
    parts.append(
        _table(
            ["Gravité", "Début", "Incident", "Message"],
            [
                [str(r.severity), f"{r.start_date:%d/%m/%Y}", r.incident_id, r.message]
                for r in ranked.itertuples()
            ],
        )
    )
    if results is not None:
        parts.append("## Évaluation sur les anomalies injectées")
        parts.append(
            "Précision : part des alertes qui correspondent à une anomalie injectée. Rappel : "
            "part des anomalies signalées. Avec quelques anomalies par famille, une seule "
            "détection change beaucoup les pourcentages."
        )
        parts.append(evaluation_table(results))
        partial = [
            f"{NAMES[f]} : {_percent(share)} de la période"
            for f, share in forest_coverage.items()
            if share < 0.99
        ]
        if partial:
            parts.append(
                "L'Isolation Forest manquait d'historique et n'a noté qu'une partie de la "
                "surveillance (" + " ; ".join(partial) + "). Sa comparaison y est incomplète."
            )
    return "\n\n".join(parts) + "\n"
