"""Scénario de démonstration du MVP, sans modèle de langage.

« Comment organiser mes équipes le mois prochain et quel sera l'impact sur ma
trésorerie ? » Les outils calculent ; un texte fixe présente les résultats.
"""

from ea_predict.tools import Gateway

QUESTION = (
    "Comment organiser mes équipes le mois prochain et quel sera l'impact sur ma trésorerie ?"
)


def _n(value: float, digits: int = 0) -> str:
    return f"{value:,.{digits}f}".replace(",", " ").replace(".", ",")


def run_demo(gateway: Gateway) -> str:
    schedule = gateway.call("optimize_staff_schedule", {"weeks": 4})["data"]
    cash = gateway.call("forecast_cashflow", {"horizon_days": 30})["data"]
    workload = gateway.call("forecast_workload", {"days": 28})["data"]

    usual, proposed = schedule["usual_practice"], schedule["proposed"]
    position = cash["positions"][-1]
    saving = usual["overtime_cost_usd"] - proposed["overtime_cost_usd"]
    width = position["high_usd"] - position["low_usd"]
    busiest = max(workload["teams"], key=lambda t: t["total_hours"])

    busiest_name = f"{busiest['site_id']}/{busiest['department_id']}"

    lines = [f"Question : {QUESTION}", ""]
    if gateway.service.synthetic:
        lines += [
            "DONNÉES SYNTHÉTIQUES : ces résultats ne concernent aucune entreprise réelle.",
            "",
        ]
    lines += [
        f"1. Organisation des équipes, du {schedule['from']} au {schedule['to']}",
        f"   Heures supplémentaires : {_n(usual['overtime_hours'])} h avec les habitudes "
        f"actuelles, {_n(proposed['overtime_hours'])} h avec la proposition.",
        f"   Travail en attente cumulé : {_n(usual['delayed_hour_days'])} puis "
        f"{_n(proposed['delayed_hour_days'])} (heures × jours).",
        f"   Équipe la plus chargée : {busiest_name} ({_n(busiest['total_hours'])} h prévues).",
    ]
    limited = [t for t in schedule["teams"] if t["limits"]]
    for team in limited[:3]:
        lines.append(f"   Limite, {team['team']} : {' ; '.join(team['limits'])}.")
    lines += [
        "",
        f"2. Trésorerie au {position['date']}",
        f"   Aujourd'hui ({cash['as_of']}) : {_n(cash['current_cash_usd'])} USD.",
        f"   Prévue : {_n(position['cash_usd'])} USD, entre {_n(position['low_usd'])} et "
        f"{_n(position['high_usd'])} USD (couverture visée "
        f"{_n(cash['interval_coverage_target_pct'])} %).",
        f"   Effet estimé de la proposition sur les heures supplémentaires : {_n(saving)} USD "
        "d'économie sur la période.",
    ]
    if abs(saving) < width / 10:
        lines.append(
            "   Cet effet est négligeable devant l'incertitude de la prévision de trésorerie."
        )
    lines.append("   La prévision de trésorerie ne tient pas compte du nouveau planning.")
    warnings = workload["model"]["warnings"] + cash["model"]["warnings"]
    if warnings:
        lines += ["", "3. Prudence"] + [f"   - {w}" for w in warnings]
    lines += ["", f"Statut : {schedule['status']}."]
    return "\n".join(lines)
