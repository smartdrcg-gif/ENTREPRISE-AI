"""Scénarios « et si » : des hypothèses explicites appliquées à la situation connue.

Ce sont des calculs conditionnels, pas des prévisions causales démontrées.
"""

from dataclasses import replace

import numpy as np
import pandas as pd
from ea_learning.source import Source
from ea_learning.tasks.cash import MAX_AGE, collection_curve
from ea_optim.config import PlanningConfig
from ea_optim.inputs import build_teams
from ea_optim.problem import Team, measure
from ea_optim.solver import solve

CAVEAT = (
    "Résultat conditionnel aux hypothèses listées : ce n'est ni une prévision ni la preuve "
    "d'un lien de cause à effet."
)


def _result(kind: str, baseline: dict, scenario: dict, assumptions: list[str]) -> dict:
    def rounded(values: dict) -> dict:
        return {k: round(float(v), 2) for k, v in values.items()}

    shared = baseline.keys() & scenario.keys()
    return {
        "type": kind,
        "baseline": rounded(baseline),
        "scenario": rounded(scenario),
        "difference": rounded({k: scenario[k] - baseline[k] for k in sorted(shared)}),
        "assumptions": assumptions,
        "note": CAVEAT,
    }


def _collection(source: Source) -> np.ndarray:
    """Part encaissée à chaque âge, d'après les factures connues."""
    last = source.days[-1]
    invoices = source["invoice"]
    receipts = source["payment"]
    receipts = receipts[receipts["category"] == "customer_receipt"]
    paid_on = invoices["invoice_id"].map(receipts.groupby("reference_id")["date"].first())
    paid = paid_on.notna().to_numpy()
    age = (paid_on.fillna(last) - invoices["date"]).dt.days.clip(lower=0).to_numpy(int)
    return collection_curve(age, paid, invoices["amount_usd"].to_numpy())


def _recent_sales(source: Source, days: int = 90) -> pd.DataFrame:
    sales = source["sales_line"]
    return sales[sales["date"] > source.days[-1] - pd.Timedelta(days=days)]


def customer_loss(source: Source, customer_id: str, horizon: int) -> dict:
    """Le client cesse d'acheter ; les achats correspondants sont évités."""
    sales = _recent_sales(source)
    orders = source["sales_order"].set_index("order_id")["customer_id"]
    mine = sales[sales["order_id"].map(orders) == customer_id]
    if mine.empty:
        raise ValueError(f"aucune vente récente pour le client {customer_id}")
    window = min(90, len(source.days))
    total_daily = sales["amount_usd"].sum() / window
    lost_daily = mine["amount_usd"].sum() / window
    cost = source["stock_movement"]
    cost = cost[cost["movement_type"] == "sale"].groupby("product_id")["unit_cost_original"].last()

    def goods(frame: pd.DataFrame) -> float:
        return float((frame["quantity"] * frame["product_id"].map(cost)).sum()) / window

    curve = _collection(source)
    # Une vente du jour k est encaissée avant la fin avec la probabilité F(horizon - k).
    received = float(curve[: min(horizon, MAX_AGE)].sum())
    total_goods, lost_goods = goods(sales), goods(mine)
    terms = float(source["supplier"]["payment_terms_days"].fillna(0).mean())
    paid_days = max(0.0, horizon - terms)
    baseline = {
        "revenue_usd": total_daily * horizon,
        "gross_margin_usd": (total_daily - total_goods) * horizon,
    }
    scenario = {
        "revenue_usd": (total_daily - lost_daily) * horizon,
        "gross_margin_usd": (total_daily - total_goods - lost_daily + lost_goods) * horizon,
    }
    result = _result(
        "customer_loss",
        baseline,
        scenario,
        [
            f"Le client {customer_id} aurait continué à acheter comme sur les 90 derniers jours.",
            "Ses achats ne sont repris par aucun autre client.",
            "Les achats de marchandises correspondants sont supprimés dès le premier jour, "
            f"et auraient été payés après {terms:.0f} jours en moyenne.",
            "Encaissements décalés selon les délais de paiement observés (tous clients).",
        ],
    )
    result["cash_effect_usd"] = round(lost_goods * paid_days - lost_daily * received, 2)
    result["share_of_revenue_pct"] = round(100 * lost_daily / total_daily, 2)
    return result


def fx_shock(source: Source, change_pct: float, horizon: int, elasticity: float) -> dict:
    """Le nombre de francs pour un dollar varie de `change_pct` %."""
    factor = 1 + change_pct / 100
    last = source.days[-1]
    cash = source["cash_position"]
    today = cash[cash["date"] == last]
    cdf_cash = float(today.loc[today["currency"] == "CDF", "amount_usd"].sum())

    invoices = source["invoice"]
    settled = set(source["payment"].query("category == 'customer_receipt'")["reference_id"])
    settled |= set(source["write_off"]["invoice_id"])
    open_cdf = invoices[(invoices["currency"] == "CDF") & ~invoices["invoice_id"].isin(settled)]
    receivables = float(open_cdf["amount_usd"].sum())

    window = min(90, len(source.days))
    revenue_daily = float(_recent_sales(source)["amount_usd"].sum()) / window
    salaries = source["contract"]
    cdf_payroll = float(salaries.loc[salaries["currency"] == "CDF", "amount_original"].sum())
    rate = float(source["fx_rate"].sort_values("date")["rate"].iloc[-1])
    payroll_months = horizon / 30.44
    volume = factor**elasticity
    baseline = {
        "cdf_cash_value_usd": cdf_cash,
        "cdf_receivables_value_usd": receivables,
        "revenue_usd": revenue_daily * horizon,
        "cdf_base_salaries_usd": cdf_payroll / rate * payroll_months,
    }
    scenario = {
        "cdf_cash_value_usd": cdf_cash / factor,
        "cdf_receivables_value_usd": receivables / factor,
        "revenue_usd": revenue_daily * horizon * volume,
        "cdf_base_salaries_usd": cdf_payroll / (rate * factor) * payroll_months,
    }
    return _result(
        "fx_shock",
        baseline,
        scenario,
        [
            f"Taux USD/CDF : variation immédiate et durable de {change_pct:+.1f} %.",
            "Soldes et créances en francs gardent leur montant en francs.",
            f"Élasticité des volumes au taux : {elasticity} (hypothèse configurée, non "
            "estimée sur vos données). Les prix en dollars restent inchangés.",
            "Les salaires fixés en francs ne sont pas réévalués.",
            "Les autres charges et les prix fournisseurs ne réagissent pas.",
        ],
    )


def hire(
    source: Source,
    employees: pd.DataFrame,
    employee_skills: pd.DataFrame,
    demand: pd.DataFrame,
    planning: PlanningConfig,
    holidays: list[tuple[int, int]],
    site_id: str,
    department_id: str,
    count: int,
    charge_rate: float,
) -> dict:
    """Ajoute des personnes à une équipe et recalcule son planning."""
    wanted = demand[(demand["site_id"] == site_id) & (demand["department_id"] == department_id)]
    if wanted.empty:
        raise ValueError(f"équipe inconnue : {site_id}/{department_id}")
    team = build_teams(source, employees, employee_skills, wanted, planning, holidays)[0]
    salary = float(np.mean(team.hourly_cost)) * planning.costs.monthly_hours
    larger = _with_recruits(team, count)

    months = len(team.dates) / 30.44

    def evaluate(candidate: Team, recruits: int) -> dict:
        metrics = measure(candidate, solve(candidate, planning).plan, planning)
        added = recruits * salary * (1 + charge_rate) * months
        return {
            "headcount": len(candidate.employees),
            "overtime_hours": metrics.overtime_hours,
            "overtime_cost_usd": metrics.overtime_cost_usd,
            "delayed_hour_days": metrics.delayed_hour_days,
            "final_backlog_hours": metrics.final_backlog_hours,
            "overtime_plus_new_salaries_usd": metrics.overtime_cost_usd + added,
        }

    result = _result(
        "hire",
        evaluate(team, 0),
        evaluate(larger, count),
        [
            f"{count} personne(s) disponible(s) dès le premier jour, aussi productive(s) que "
            "l'équipe en place, au salaire moyen de l'équipe.",
            f"Charges patronales : {charge_rate:.0%} (hypothèse configurée). Recrutement, "
            "formation et équipement non comptés.",
            "La charge de travail prévue ne change pas avec l'effectif.",
        ],
    )
    result["team"] = team.name
    result["period"] = f"{team.dates[0].date()} au {team.dates[-1].date()}"
    return result


def _with_recruits(team: Team, count: int) -> Team:
    days = len(team.dates)
    closed = ~team.available.any(axis=0)
    return replace(
        team,
        employees=[*team.employees, *(f"NOUVEAU-{i + 1}" for i in range(count))],
        hourly_cost=np.append(team.hourly_cost, np.full(count, team.hourly_cost.mean())),
        skills={k: np.append(v, np.zeros(count, bool)) for k, v in team.skills.items()},
        available=np.vstack([team.available, np.tile(~closed, (count, 1))]).reshape(-1, days),
        usual_rest=np.append(team.usual_rest, np.full(count, -1)),
        worked_before=np.vstack(
            [team.worked_before, np.zeros((count, team.worked_before.shape[1]), bool)]
        ),
    )
