"""Graphe causal du simulateur : la vérité terrain des explications futures."""

from typing import Any

from .config import SimulationConfig

# (cause, effet, signe, mécanisme)
_EDGES = [
    ("fx_rate", "demand", "-", "(fx[t] / fx[0]) ^ fx_elasticity"),
    ("calendar", "demand", "+/-", "tendance, pics annuels, jour de semaine, jours fériés"),
    ("unit_price", "demand", "-", "effet_prix ^ price_elasticity"),
    ("active_customers", "demand", "+", "part du volume client encore active sur le site"),
    ("demand", "sales", "+", "ventes = min(demande servable, stock)"),
    ("stock", "sales", "+", "une rupture crée des ventes perdues"),
    ("outage", "sales", "-", "capacité du site réduite"),
    ("sales", "stock", "-", "sorties de stock"),
    ("goods_receipts", "stock", "+", "entrées de stock"),
    ("stock_error", "stock", "-", "ajustement d'inventaire"),
    ("demand", "purchase_orders", "+", "politique (s, S) sur la demande observée"),
    ("stock", "purchase_orders", "-", "commande quand la position passe sous le point s"),
    ("purchase_orders", "goods_receipts", "+", "réception après le délai fournisseur"),
    ("supplier_delay", "goods_receipts", "-", "délai de livraison allongé"),
    ("sales", "workload_hours", "+", "unités vendues × heures par unité"),
    ("backlog", "workload_hours", "+", "travail non traité reporté"),
    ("absences", "capacity_hours", "-", "présents × heures par jour"),
    ("abnormal_absenteeism", "absences", "+", "probabilité d'absence accrue"),
    ("outage", "capacity_hours", "-", "capacité du site réduite"),
    ("workload_hours", "overtime_hours", "+", "max(0, besoin - capacité), plafonné"),
    ("capacity_hours", "overtime_hours", "-", "moins de capacité, plus d'heures sup"),
    ("workload_hours", "backlog", "+", "besoin au-delà de la capacité et du plafond"),
    ("overtime_hours", "payroll", "+", "heures sup majorées"),
    ("sales", "invoices", "+", "une facture par commande, au taux du jour"),
    ("fx_rate", "invoices", "+/-", "conversion des montants en CDF"),
    ("invoices", "cash_receipts", "+", "encaissement différé"),
    ("payment_delay", "cash_receipts", "-", "loi lognormale autour du DSO"),
    ("bad_debt", "cash_receipts", "-", "créances irrécouvrables"),
    ("cash_receipts", "cash_position", "+", "encaissements"),
    ("goods_receipts", "supplier_payments", "+", "paiement à l'échéance"),
    ("payroll", "cash_position", "-", "net, cotisations et impôt"),
    ("supplier_payments", "cash_position", "-", "décaissements"),
    ("operating_expenses", "cash_position", "-", "décaissements"),
    ("expense_fraud", "operating_expenses", "+", "dépenses fictives sur un centre de coût"),
    ("sales", "turnover_tax", "+", "taxe simplifiée sur le chiffre d'affaires"),
    ("turnover_tax", "cash_position", "-", "décaissements"),
    ("fx_rate", "cash_position", "+/-", "réévaluation en USD du solde CDF"),
]


def causal_graph(config: SimulationConfig) -> dict[str, Any]:
    nodes = sorted({name for edge in _EDGES for name in edge[:2]})
    return {
        "synthetic": True,
        "nodes": nodes,
        "edges": [
            {"source": source, "target": target, "sign": sign, "mechanism": mechanism}
            for source, target, sign, mechanism in _EDGES
        ],
        "parameters": {
            "fx_elasticity": config.demand.fx_elasticity,
            "price_elasticity": config.demand.price_elasticity,
            "dso_days_mean": config.payments.dso_days_mean,
            "overtime_cost_multiplier": config.workforce.overtime_cost_multiplier,
            "hours_per_unit": {d.name: d.hours_per_unit for d in config.workforce.departments},
        },
    }
