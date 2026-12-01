"""Catalogue d'outils typés et point de passage unique : droits, confirmation, journal."""

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .access import AccessDenied, AccessPolicy, AuditLog
from .service import TenantService

Identifier = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")]
Coverage = Literal[0.8, 0.95]


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PeriodArgs(Args):
    start: date | None = Field(
        None, description="début AAAA-MM-JJ ; défaut : 30 jours avant la fin"
    )
    end: date | None = Field(None, description="fin AAAA-MM-JJ ; défaut : dernier jour connu")


class SalesArgs(Args):
    days: Annotated[int, Field(ge=1, le=90, description="nombre de jours à prévoir")] = 28
    site_id: Identifier | None = Field(None, description="par exemple SIT-0001 ; vide : tous")
    product_id: Identifier | None = Field(None, description="exige aussi site_id")
    coverage: Coverage = 0.8


class CashArgs(Args):
    horizon_days: Annotated[int, Field(ge=30, le=90, description="30 à 90 jours")] = 90
    coverage: Coverage = 0.8


class WorkloadArgs(Args):
    days: Annotated[int, Field(ge=1, le=28)] = 28
    site_id: Identifier | None = None


class AnomalyArgs(Args):
    start: date | None = Field(None, description="défaut : 90 jours avant la fin")
    end: date | None = None
    min_severity: Annotated[int, Field(ge=0, le=100)] = 0
    limit: Annotated[int, Field(ge=1, le=50)] = 10


class VarianceArgs(Args):
    metric: Literal["revenue", "cash_flow"]
    start: date
    end: date
    reference_start: date
    reference_end: date


class ScheduleArgs(Args):
    weeks: Annotated[int, Field(ge=1, le=6)] = 4


class ReplenishmentArgs(Args):
    site_id: Identifier | None = Field(None, description="vide : tous les sites")
    budget_usd: Annotated[float, Field(ge=0)] | None = Field(
        None, description="plafond d'achat en USD ; vide : sans limite"
    )
    limit: Annotated[int, Field(ge=1, le=50)] = 10


class ScenarioArgs(Args):
    type: Literal["customer_loss", "fx_shock", "hire"]
    horizon_days: Annotated[int, Field(ge=7, le=90)] = 30
    customer_id: Identifier | None = Field(None, description="requis pour customer_loss")
    change_pct: Annotated[float, Field(ge=-50, le=100)] | None = Field(
        None, description="requis pour fx_shock : variation en % des francs pour un dollar"
    )
    site_id: Identifier | None = Field(None, description="requis pour hire")
    department_id: Identifier | None = Field(None, description="requis pour hire")
    count: Annotated[int, Field(ge=1, le=20)] = 1

    @model_validator(mode="after")
    def _required_by_type(self) -> "ScenarioArgs":
        needed = {
            "customer_loss": ["customer_id"],
            "fx_shock": ["change_pct"],
            "hire": ["site_id", "department_id"],
        }[self.type]
        missing = [name for name in needed if getattr(self, name) is None]
        if missing:
            raise ValueError(f"paramètres requis pour {self.type} : {', '.join(missing)}")
        return self


class FeedbackArgs(Args):
    recommendation_id: Identifier = Field(description="identifiant d'alerte ou de recommandation")
    verdict: Literal["relevant", "false_positive", "applied", "rejected"]
    comment: Annotated[str, Field(max_length=500)] | None = None


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args: type[Args]
    risk: Literal["read", "compute", "write"]
    run: Callable[["Gateway", Any], dict]


TOOLS: dict[str, Tool] = {
    tool.name: tool
    for tool in (
        Tool(
            "get_business_kpis",
            "Indicateurs de direction d'une période (ventes, marge, trésorerie, heures "
            "supplémentaires, absences), comparés à la période précédente.",
            PeriodArgs,
            "read",
            lambda g, a: g.service.business_kpis(a.start, a.end),
        ),
        Tool(
            "get_financial_summary",
            "Synthèse financière : produits, charges, résultat, créances, dettes fournisseurs "
            "et trésorerie par devise.",
            PeriodArgs,
            "read",
            lambda g, a: g.service.financial_summary(a.start, a.end),
        ),
        Tool(
            "forecast_sales",
            "Prévision des ventes en unités, avec intervalles, après le dernier jour connu.",
            SalesArgs,
            "read",
            lambda g, a: g.service.forecast_sales(a.days, a.site_id, a.product_id, a.coverage),
        ),
        Tool(
            "forecast_cashflow",
            "Prévision de la trésorerie en USD à 30-90 jours, avec intervalles et flux attendus.",
            CashArgs,
            "read",
            lambda g, a: g.service.forecast_cashflow(a.horizon_days, a.coverage),
        ),
        Tool(
            "forecast_workload",
            "Charge de travail prévue en heures, par service et par site.",
            WorkloadArgs,
            "read",
            lambda g, a: g.service.forecast_workload(a.days, a.site_id),
        ),
        Tool(
            "detect_anomalies",
            "Alertes sur une période (dépenses, sites, absences, stocks, fournisseurs, clients).",
            AnomalyArgs,
            "read",
            lambda g, a: g.service.anomalies(
                g.policy.families(g.role), a.start, a.end, a.min_severity, a.limit
            ),
        ),
        Tool(
            "explain_variance",
            "Décompose l'écart de chiffre d'affaires (volume, prix) ou de flux de trésorerie "
            "entre deux périodes.",
            VarianceArgs,
            "read",
            lambda g, a: g.service.explain_variance(
                a.metric, a.start, a.end, a.reference_start, a.reference_end
            ),
        ),
        Tool(
            "optimize_staff_schedule",
            "Propose un planning du personnel pour les semaines à venir et le compare aux "
            "habitudes actuelles. Calcul d'environ une minute.",
            ScheduleArgs,
            "compute",
            lambda g, a: g.service.staff_schedule(a.weeks),
        ),
        Tool(
            "optimize_replenishment",
            "Propose les commandes fournisseurs à passer aujourd'hui (quantités, coût, "
            "urgence), avec un budget facultatif.",
            ReplenishmentArgs,
            "compute",
            lambda g, a: g.service.replenishment(a.site_id, a.budget_usd, a.limit),
        ),
        Tool(
            "simulate_scenario",
            "Scénario « et si » : perte d'un client, variation du taux de change ou "
            "recrutement dans une équipe. Résultats sous hypothèses explicites.",
            ScenarioArgs,
            "compute",
            lambda g, a: g.service.scenario(
                a.type,
                a.horizon_days,
                a.customer_id,
                a.change_pct,
                a.site_id,
                a.department_id,
                a.count,
            ),
        ),
        Tool(
            "submit_recommendation_feedback",
            "Enregistre le retour d'un utilisateur sur une alerte ou une recommandation.",
            FeedbackArgs,
            "write",
            lambda g, a: g.service.record_feedback(a.recommendation_id, a.verdict, a.comment),
        ),
    )
}


class ConfirmationRequired(PermissionError):
    pass


class Gateway:
    """Accès aux outils pour un utilisateur d'un rôle donné, sur un seul tenant."""

    def __init__(
        self,
        service: TenantService,
        policy: AccessPolicy,
        audit: AuditLog,
        role: str,
        channel: str,
    ) -> None:
        self.service = service
        self.policy = policy
        self.audit = audit
        self.role = role
        self.channel = channel

    def tools(self, include_write: bool = True) -> list[Tool]:
        return [
            tool
            for name, tool in TOOLS.items()
            if self.policy.allows(self.role, name) and (include_write or tool.risk != "write")
        ]

    def call(self, name: str, arguments: dict | None = None, confirmed: bool = False) -> dict:
        """`confirmed` vient de l'humain : il ne fait pas partie des arguments du modèle."""
        started = time.perf_counter()
        status = "error"
        try:
            tool = TOOLS.get(name)
            if tool is None or not self.policy.allows(self.role, name):
                status = "denied"
                raise AccessDenied(f"outil non autorisé pour le rôle {self.role} : {name}")
            try:
                parsed = tool.args.model_validate(arguments or {})
            except ValidationError as error:
                status = "invalid"
                details = "; ".join(
                    f"{'.'.join(map(str, e['loc']))} : {e['msg']}" for e in error.errors()
                )
                raise ValueError(f"arguments invalides ({details})") from error
            if tool.risk == "write" and not confirmed:
                status = "unconfirmed"
                raise ConfirmationRequired("une confirmation humaine est requise")
            data = tool.run(self, parsed)
            status = "ok"
            return {
                "tool": name,
                "tenant_id": self.service.tenant_id,
                "synthetic_data": self.service.synthetic,
                "data": data,
            }
        finally:
            self.audit.record(
                tenant_id=self.service.tenant_id,
                role=self.role,
                channel=self.channel,
                tool=name,
                arguments=arguments or {},
                status=status,
                duration_ms=round(1000 * (time.perf_counter() - started)),
            )
