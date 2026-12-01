"""Services d'un tenant : tous les chiffres sont calculés ici, à partir du canonique.

Les résultats sont des agrégats : aucune donnée individuelle sur le personnel ou les
paiements n'en sort.
"""

import json
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from ea_canonical.zones import DataLake
from ea_learning.anomaly.config import load_config as load_anomaly_config
from ea_learning.anomaly.pipeline import run as run_detection
from ea_learning.config import load_config as load_learning_config
from ea_learning.forecast import load_saved, predict_ahead
from ea_learning.source import Source, load_source
from ea_optim.config import load_config as load_planning_config
from ea_optim.inputs import planning_origin
from ea_optim.pipeline import plan as run_planning
from ea_optim.replenishment import load_config as load_replenishment_config
from ea_optim.replenishment import propose as propose_replenishment

from . import scenarios


@dataclass(frozen=True)
class Paths:
    """Emplacements d'une installation, relatifs à son dossier racine."""

    root: Path

    @property
    def models(self) -> Path:
        return self.root / "data" / "models"

    @property
    def audit(self) -> Path:
        return self.root / "data" / "audit"

    @property
    def feedback(self) -> Path:
        return self.root / "data" / "feedback"

    def config(self, name: str) -> Path:
        return self.root / "configs" / f"{name}.yaml"


def _round(value: float, digits: int = 2) -> float:
    return round(float(value), digits)


def _change(current: float, previous: float) -> float | None:
    """Variation en pourcentage ; None si la période de référence est nulle."""
    return _round(100 * (current - previous) / abs(previous), 1) if previous else None


class TenantService:
    def __init__(self, data_dir: str | Path, paths: Paths) -> None:
        data_dir = Path(data_dir).resolve()
        self.lake = DataLake(data_dir.parent, data_dir.name)
        self.tenant_id = self.lake.tenant_id
        self.paths = paths
        metadata_file = data_dir / "metadata.json"
        metadata = (
            json.loads(metadata_file.read_text(encoding="utf-8")) if metadata_file.exists() else {}
        )
        self.synthetic = bool(metadata.get("synthetic", False))
        self.source: Source = load_source(self.lake)
        self._cache: dict[str, object] = {}
        self._lock = threading.RLock()

    @property
    def first_day(self) -> pd.Timestamp:
        return self.source.days[0]

    @property
    def last_day(self) -> pd.Timestamp:
        return self.source.days[-1]

    def _cached(self, key: str, build):
        with self._lock:
            if key not in self._cache:
                self._cache[key] = build()
            return self._cache[key]

    def _period(self, start, end) -> tuple[pd.Timestamp, pd.Timestamp]:
        end = self.last_day if end is None else pd.Timestamp(end)
        start = end - pd.Timedelta(days=29) if start is None else pd.Timestamp(start)
        if not self.first_day <= start <= end <= self.last_day:
            raise ValueError(
                f"période hors des données ({self.first_day.date()} à {self.last_day.date()})"
            )
        return start, end

    def _between(self, table: str, start, end) -> pd.DataFrame:
        frame = self.source[table]
        return frame[frame["date"].between(start, end)]

    # --- Comprendre -----------------------------------------------------------

    def _measures(self, start: pd.Timestamp, end: pd.Timestamp) -> dict[str, float]:
        sales = self._between("sales_line", start, end)
        lines = self._cached("entry_line", lambda: self.lake.read_canonical("entry_line"))
        lines = lines[lines["date"].between(start, end)]
        net = (lines["debit_usd"] - lines["credit_usd"]).groupby(lines["account_code"]).sum()
        goods = net.get("601", 0.0) + net.get("6031", 0.0)
        shifts = self._between("shift", start, end)
        absences = self._between("absence", start, end)
        workload = self._between("workload_day", start, end)
        revenue = float(sales["amount_usd"].sum())
        cash = self.source["cash_position"]
        return {
            "revenue_usd": revenue,
            "units_sold": float(sales["quantity"].sum()),
            "gross_margin_pct": 100 * (revenue - goods) / revenue if revenue else 0.0,
            "closing_cash_usd": float(cash.loc[cash["date"] == end, "amount_usd"].sum()),
            "overtime_hours": float(workload["overtime_hours"].sum()),
            "absence_rate_pct": 100 * len(absences) / len(shifts) if len(shifts) else 0.0,
        }

    def business_kpis(self, start=None, end=None) -> dict:
        """Indicateurs d'une période, comparés à la période précédente de même durée."""
        start, end = self._period(start, end)
        length = end - start + pd.Timedelta(days=1)
        current = self._measures(start, end)
        previous = None
        if start - length >= self.first_day:
            previous = self._measures(start - length, start - pd.Timedelta(days=1))
        indicators = {}
        for name, value in current.items():
            entry = {"value": _round(value)}
            if previous:
                entry["previous"] = _round(previous[name])
                entry["change_pct"] = _change(value, previous[name])
            indicators[name] = entry
        return {"start": str(start.date()), "end": str(end.date()), "indicators": indicators}

    def financial_summary(self, start=None, end=None) -> dict:
        start, end = self._period(start, end)
        lines = self._cached("entry_line", lambda: self.lake.read_canonical("entry_line"))
        accounts = self._cached("account", lambda: self.lake.read_canonical("account"))
        labels = accounts.set_index("account_code")["label"]
        period = lines[lines["date"].between(start, end)]
        net = (period["debit_usd"] - period["credit_usd"]).groupby(period["account_code"]).sum()
        income = {c: -v for c, v in net.items() if c.startswith("7")}
        expense = {c: v for c, v in net.items() if c.startswith("6")}

        until = lines[lines["date"] <= end]
        balance = (until["debit_usd"] - until["credit_usd"]).groupby(until["account_code"]).sum()
        cash = self.source["cash_position"]
        closing = cash[cash["date"] == end]

        def listing(values: dict) -> list[dict]:
            ordered = sorted(values.items(), key=lambda item: -abs(item[1]))
            return [
                {"account": c, "label": labels.get(c, c), "amount_usd": _round(v)}
                for c, v in ordered
            ]

        return {
            "start": str(start.date()),
            "end": str(end.date()),
            "income_usd": _round(sum(income.values())),
            "expense_usd": _round(sum(expense.values())),
            "result_usd": _round(sum(income.values()) - sum(expense.values())),
            "income": listing(income),
            "expense": listing(expense),
            "customer_receivables_usd": _round(balance.get("411", 0.0)),
            "supplier_payables_usd": _round(-balance.get("401", 0.0)),
            "cash_by_currency": [
                {
                    "currency": r.currency,
                    "amount": _round(r.amount_original),
                    "amount_usd": _round(r.amount_usd),
                }
                for r in closing.itertuples()
            ],
            "note": "Comptabilité simplifiée ; le résultat n'est pas la trésorerie.",
        }

    def explain_variance(self, metric: str, start, end, reference_start, reference_end) -> dict:
        """Décomposition comptable exacte de l'écart entre deux périodes."""
        start, end = self._period(start, end)
        before, until = self._period(reference_start, reference_end)
        if metric == "revenue":
            return self._revenue_variance((before, until), (start, end))
        return self._cash_variance((before, until), (start, end))

    def _revenue_variance(self, reference, current) -> dict:
        def by_product(period):
            sales = self._between("sales_line", *period)
            return sales.groupby("product_id")[["quantity", "amount_usd"]].sum()

        a, b = by_product(reference), by_product(current)
        both = a.index.intersection(b.index)
        price_a = a.loc[both, "amount_usd"] / a.loc[both, "quantity"]
        price_b = b.loc[both, "amount_usd"] / b.loc[both, "quantity"]
        volume = (b.loc[both, "quantity"] - a.loc[both, "quantity"]) * price_a
        price = (price_b - price_a) * b.loc[both, "quantity"]
        new = b.loc[b.index.difference(a.index), "amount_usd"].sum()
        gone = a.loc[a.index.difference(b.index), "amount_usd"].sum()
        change = b["amount_usd"].sum() - a["amount_usd"].sum()
        largest = (volume + price).sort_values(key=np.abs, ascending=False).head(5)
        return {
            "metric": "revenue",
            "reference_usd": _round(a["amount_usd"].sum()),
            "current_usd": _round(b["amount_usd"].sum()),
            "change_usd": _round(change),
            "effects_usd": {
                "volume": _round(volume.sum()),
                "price_including_exchange_rate": _round(price.sum()),
                "new_products": _round(new),
                "products_no_longer_sold": _round(-gone),
            },
            "largest_products": [
                {"product_id": p, "change_usd": _round(v)} for p, v in largest.items()
            ],
            "note": "Décomposition comptable : elle dit d'où vient l'écart, pas pourquoi "
            "les volumes ou les prix ont changé.",
        }

    def _cash_variance(self, reference, current) -> dict:
        payments = self.source["payment"]
        payments = payments[payments["category"] != "fx_conversion"]

        def flows(period):
            rows = payments[payments["date"].between(*period)]
            signed = rows["amount_usd"].where(rows["direction"] == "in", -rows["amount_usd"])
            return signed.groupby(rows["category"]).sum()

        a, b = flows(reference), flows(current)
        change = b.subtract(a, fill_value=0).sort_values(key=np.abs, ascending=False)
        return {
            "metric": "cash_flow",
            "reference_net_flow_usd": _round(a.sum()),
            "current_net_flow_usd": _round(b.sum()),
            "change_usd": _round(b.sum() - a.sum()),
            "effects_usd": {str(k): _round(v) for k, v in change.items()},
            "note": "Écart des flux nets réels, hors conversions entre devises et "
            "réévaluation du franc congolais.",
        }

    # --- Prévoir --------------------------------------------------------------

    def _model(self, task: str):
        saved = self._cached(
            f"model:{task}", lambda: load_saved(self.paths.models, self.tenant_id, task)
        )
        warnings = []
        if saved.card["training_period"][1] != str(self.last_day.date()):
            warnings.append(
                "le modèle n'a pas été entraîné sur les dernières données : relancer l'entraînement"
            )
        if not saved.card["model_beats_reference_on_validation"]:
            warnings.append("aucun modèle n'a battu la référence simple : c'est elle qui répond")
        elif not saved.card["confirmed_on_test"]:
            warnings.append("le gain du modèle n'est pas confirmé sur la période de test")
        return saved, warnings

    def _ahead(self, task: str, saved, days: int) -> pd.DataFrame:
        config = self._cached(
            "learning", lambda: load_learning_config(self.paths.config("learning"))
        )
        return predict_ahead(self.source, config, task, saved, days)

    @staticmethod
    def _model_info(saved, warnings: list[str]) -> dict:
        test = {m["method"]: m["wape"] for m in saved.card["metrics"] if m["split"] == "test"}
        return {
            "code": saved.card["code"],
            "method": saved.card["method"],
            "test_error_wape_pct": _round(100 * test[saved.card["method"]], 1),
            "warnings": warnings,
        }

    def forecast_sales(
        self, days: int, site_id: str | None, product_id: str | None, coverage: float
    ) -> dict:
        saved, warnings = self._model("sales")
        if product_id and not site_id:
            raise ValueError("préciser le site pour prévoir un produit")
        frame = self._ahead("sales", saved, days)
        parts = frame["series_id"].str.split("/", expand=True)
        if site_id:
            if site_id not in set(parts[0]):
                raise ValueError(f"site inconnu : {site_id}")
            frame = frame[parts[0] == site_id]
            parts = parts[parts[0] == site_id]
        if product_id:
            if product_id not in set(parts[1]):
                raise ValueError(f"produit inconnu : {product_id}")
            frame = frame[parts[1] == product_id]
            calibration = saved.content["calibration"]
        else:
            if "aggregates" not in saved.content:
                raise ValueError("modèle trop ancien : relancer « ea-learn train --task sales »")
            calibration = saved.content["aggregates"]["site" if site_id else "total"]
            frame = frame.groupby(["target", "horizon"], as_index=False)["forecast"].sum()
        low, high = calibration.interval(
            frame, frame["forecast"].to_numpy(), coverage, non_negative=True
        )
        frame = frame.assign(low=low, high=high).sort_values("target")
        daily = [
            {
                "date": str(r.target.date()),
                "units": _round(r.forecast, 1),
                "low": _round(r.low, 1),
                "high": _round(r.high, 1),
            }
            for r in frame.itertuples()
        ]
        weekly = frame.groupby((frame["horizon"] - 1) // 7)["forecast"].sum()
        return {
            "scope": {"site_id": site_id or "tous", "product_id": product_id or "tous"},
            "unit": "unités vendues",
            "total_units": _round(frame["forecast"].sum(), 0),
            "weekly_units": [_round(v, 0) for v in weekly],
            "interval_coverage_target_pct": _round(100 * coverage, 0),
            "daily": daily,
            "note": "Les intervalles valent pour chaque jour ; ils ne s'additionnent pas.",
            "model": self._model_info(saved, warnings),
        }

    def forecast_cashflow(self, horizon_days: int, coverage: float) -> dict:
        saved, warnings = self._model("cash")
        frame = self._ahead("cash", saved, horizon_days)
        low, high = saved.content["calibration"].interval(
            frame, frame["forecast"].to_numpy(), coverage, non_negative=False
        )
        positions = [
            {
                "horizon_days": int(r.horizon),
                "date": str(r.target.date()),
                "cash_usd": _round(r.forecast, 0),
                "low_usd": _round(a, 0),
                "high_usd": _round(b, 0),
            }
            for r, a, b in zip(frame.itertuples(), low, high, strict=True)
        ]
        detail = frame[frame["horizon"] == frame["horizon"].max()].iloc[0]
        components = {
            name: _round(detail[name], 0)
            for name in frame.columns
            if name.startswith(("receipts", "payments", "payroll", "contributions", "other_"))
        }
        warnings.append(
            "prévision de trésorerie fondée sur peu de périodes indépendantes : à confirmer"
        )
        return {
            "current_cash_usd": _round(frame["closing"].iloc[0], 0),
            "as_of": str(self.last_day.date()),
            "positions": positions,
            "interval_coverage_target_pct": _round(100 * coverage, 0),
            "expected_flows_to_last_horizon_usd": components,
            "model": self._model_info(saved, warnings),
        }

    def forecast_workload(self, days: int, site_id: str | None) -> dict:
        saved, warnings = self._model("workload")
        frame = self._ahead("workload", saved, days)
        parts = frame["series_id"].str.split("/", expand=True)
        frame = frame.assign(site_id=parts[0], department_id=parts[1])
        if site_id:
            if site_id not in set(parts[0]):
                raise ValueError(f"site inconnu : {site_id}")
            frame = frame[frame["site_id"] == site_id]
        calibration = saved.content["calibration"]
        low, high = calibration.interval(
            frame, frame["forecast"].to_numpy(), 0.8, non_negative=True
        )
        frame = frame.assign(low=low, high=high)
        teams = []
        for (site, department), group in frame.groupby(["site_id", "department_id"]):
            teams.append(
                {
                    "site_id": site,
                    "department_id": department,
                    "total_hours": _round(group["forecast"].sum(), 0),
                    "average_daily_hours": _round(group["forecast"].mean(), 1),
                    "peak_day": str(group.loc[group["forecast"].idxmax(), "target"].date()),
                    "peak_hours": _round(group["forecast"].max(), 1),
                    "typical_daily_margin_80pct_hours": _round(
                        (group["high"] - group["forecast"]).median(), 1
                    ),
                }
            )
        return {
            "from": str((self.last_day + pd.Timedelta(days=1)).date()),
            "days": days,
            "teams": teams,
            "model": self._model_info(saved, warnings),
        }

    # --- Détecter -------------------------------------------------------------

    def anomalies(
        self, families: list[str], start=None, end=None, min_severity: int = 0, limit: int = 20
    ) -> dict:
        end = self.last_day if end is None else pd.Timestamp(end)
        start = end - pd.Timedelta(days=89) if start is None else pd.Timestamp(start)
        start, end = self._period(start, end)
        config = load_anomaly_config(self.paths.config("anomaly"))
        alerts = self._cached("alerts", lambda: run_detection(self.source, config).alerts)
        selected = alerts[
            alerts["family"].isin(families)
            & (alerts["end_date"] >= start)
            & (alerts["start_date"] <= end)
            & (alerts["severity"] >= min_severity)
        ].sort_values(["severity", "start_date"], ascending=False)
        return {
            "start": str(start.date()),
            "end": str(end.date()),
            "families_visible": families,
            "total": int(len(selected)),
            "alerts": [
                {
                    "alert_id": r.alert_id,
                    "incident_id": r.incident_id,
                    "family": r.family,
                    "start_date": str(r.start_date.date()),
                    "severity": int(r.severity),
                    "severity_label": r.severity_label,
                    "estimated_impact_usd": _round(r.impact_usd, 0),
                    "message": r.message,
                }
                for r in selected.head(limit).itertuples()
            ],
            "note": "Une alerte est un signal à examiner, jamais une preuve de fraude.",
        }

    # --- Optimiser ------------------------------------------------------------

    def staff_schedule(self, weeks: int) -> dict:
        def build():
            config = load_planning_config(self.paths.config("planning"))
            config = config.model_copy(update={"weeks": weeks})
            employees = self.lake.read_canonical("employee")
            for column in ("hire_date", "end_date"):
                employees[column] = pd.to_datetime(employees[column])
            return run_planning(
                self.source,
                employees,
                self.lake.read_canonical("employee_skill"),
                config,
                load_learning_config(self.paths.config("learning")),
            )

        planning = self._cached(f"planning:{weeks}", build)
        results = planning.teams

        def total(kind: str, field: str) -> float:
            return _round(sum(getattr(getattr(r, kind), field) for r in results), 1)

        fields = (
            "overtime_hours", "overtime_cost_usd", "delayed_hour_days",
            "final_backlog_hours", "missing_skill_days", "short_days",
        )  # fmt: skip
        dates = results[0].team.dates
        return {
            "status": "proposition à valider par un responsable ; rien n'est appliqué",
            "from": str(dates[0].date()),
            "to": str(dates[-1].date()),
            "usual_practice": {f: total("usual", f) for f in fields},
            "proposed": {f: total("optimized", f) for f in fields},
            "teams": [
                {
                    "team": r.team.name,
                    "headcount": len(r.team.employees),
                    "usual_overtime_hours": _round(r.usual.overtime_hours, 1),
                    "proposed_overtime_hours": _round(r.optimized.overtime_hours, 1),
                    "solver_status": r.solution.status,
                    "limits": r.limits,
                }
                for r in results
            ],
            "forecast_method": planning.forecast.method,
            "forecast_test_error_wape_pct": _round(100 * planning.forecast.wape_test, 1),
            "note": "Gains calculés sur la charge prévue ; ils restent à vérifier.",
        }

    def replenishment(self, site_id: str | None, budget_usd: float | None, limit: int) -> dict:
        config = load_replenishment_config(self.paths.config("replenishment"))
        if budget_usd is not None:
            config = config.model_copy(update={"budget_usd": budget_usd})
        saved, warnings = self._model("sales")
        forecast = self._cached("sales:90", lambda: self._ahead("sales", saved, 90))
        proposal = propose_replenishment(self.source, forecast, config)
        lines = proposal.lines
        if site_id:
            if site_id not in set(lines["site_id"]):
                raise ValueError(f"site inconnu : {site_id}")
            if budget_usd is not None:
                raise ValueError("un budget s'applique à l'ensemble : ne pas filtrer par site")
            lines = lines[lines["site_id"] == site_id]
        orders = lines[lines["quantity"] > 0]
        # Les ruptures les plus proches d'abord.
        urgent = orders.sort_values(["days_of_stock", "cost_usd"], ascending=[True, False])
        payments = orders.groupby(orders["payment_date"].dt.strftime("%Y-%m"))["cost_usd"].sum()
        unmet = lines["needed"] - lines["quantity"]
        return {
            "status": "proposition à valider ; aucune commande n'est envoyée",
            "as_of": str(proposal.as_of.date()),
            "service_level_target_pct": _round(100 * config.service_level, 0),
            "lines_to_order": int(len(orders)),
            "total_cost_usd": _round(orders["cost_usd"].sum(), 0),
            "budget_usd": config.budget_usd,
            "units_not_funded": int(unmet.sum()),
            "lines_short_before_delivery": int((lines["urgent"] > 0).sum()),
            "payments_by_month_usd": {m: _round(v, 0) for m, v in payments.items()},
            "most_urgent": [
                {
                    "site_id": r.site_id,
                    "product_id": r.product_id,
                    "supplier_id": r.supplier_id,
                    "quantity": int(r.quantity),
                    "cost_usd": _round(r.cost_usd),
                    "on_hand": int(r.on_hand),
                    "on_order": int(r.on_order),
                    "days_of_stock": int(r.days_of_stock),
                    "expected_arrival": str(r.expected_arrival.date()),
                }
                for r in urgent.head(limit).itertuples()
            ],
            "model": self._model_info(saved, warnings),
            "note": "Délais estimés sur les commandes déjà reçues ; l'efficacité de cette "
            "règle n'a pas encore été mesurée contre les pratiques actuelles.",
        }

    # --- Scénarios « et si » --------------------------------------------------

    def scenario(
        self,
        kind: str,
        horizon_days: int,
        customer_id: str | None,
        change_pct: float | None,
        site_id: str | None,
        department_id: str | None,
        count: int,
    ) -> dict:
        assumptions = load_replenishment_config(self.paths.config("replenishment")).scenarios
        if kind == "customer_loss":
            return scenarios.customer_loss(self.source, customer_id, horizon_days)
        if kind == "fx_shock":
            return scenarios.fx_shock(
                self.source, change_pct, horizon_days, assumptions.fx_volume_elasticity
            )
        weeks = min(6, max(1, round(horizon_days / 7)))
        planning = load_planning_config(self.paths.config("planning"))
        planning = planning.model_copy(update={"weeks": weeks})
        learning = load_learning_config(self.paths.config("learning"))
        saved, warnings = self._model("workload")
        origin = planning_origin(self.last_day)
        known = self.source.until(origin)
        forecast = predict_ahead(known, learning, "workload", saved, 7 * weeks)
        parts = forecast["series_id"].str.split("/", expand=True)
        demand = pd.DataFrame(
            {
                "date": forecast["target"],
                "site_id": parts[0],
                "department_id": parts[1],
                "hours": forecast["forecast"],
            }
        )
        employees = self.lake.read_canonical("employee")
        for column in ("hire_date", "end_date"):
            employees[column] = pd.to_datetime(employees[column])
        result = scenarios.hire(
            known,
            employees,
            self.lake.read_canonical("employee_skill"),
            demand,
            planning,
            learning.calendar.holidays,
            site_id,
            department_id,
            count,
            assumptions.employer_charge_rate,
        )
        result["warnings"] = warnings
        return result

    # --- Retour utilisateur ---------------------------------------------------

    def record_feedback(self, recommendation_id: str, verdict: str, comment: str | None) -> dict:
        from ea_canonical import SCHEMA_VERSION
        from ea_canonical.entities import RecommendationFeedback

        path = self.paths.feedback / f"{self.tenant_id}.jsonl"
        with self._lock:
            number = len(path.read_text(encoding="utf-8").splitlines()) if path.exists() else 0
            identifier = f"FDB-{number + 1:06d}"
            now = pd.Timestamp.now(tz="UTC")
            record = RecommendationFeedback(
                tenant_id=self.tenant_id,
                source_system="ea-predict",
                source_record_id=identifier,
                schema_version=SCHEMA_VERSION,
                ingested_at=now.to_pydatetime(),
                feedback_id=identifier,
                recommendation_id=recommendation_id,
                date=now.date(),
                verdict=verdict,
                comment=comment,
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(record.model_dump_json() + "\n")
        return {"recorded": identifier, "recommendation_id": recommendation_id, "verdict": verdict}
