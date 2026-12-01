"""Anomalies injectées : elles modifient les données ET sont étiquetées (vérité terrain)."""

from dataclasses import dataclass

import numpy as np

from .rng import stream
from .world import World


@dataclass
class Anomaly:
    anomaly_id: str
    type: str
    start: int  # indice de jour
    end: int
    entity_type: str
    entity_id: str
    entity_index: int
    parameter: float
    magnitude: float = 0.0
    description: str = ""
    rank: int = 0  # erreur de stock : rang du produit visé, par valeur en stock

    def active(self, t: int) -> bool:
        return self.start <= t <= self.end


class AnomalyPlan:
    def __init__(self, world: World) -> None:
        self.world = world
        self.items: list[Anomaly] = []
        self._rng = stream(world.config.seed, "anomalies")
        self._plan_expense_fraud()
        self._plan_outages()
        self._plan_absenteeism()
        self._plan_stock_errors()
        self._plan_supplier_delays()
        self._plan_churn()

    def of_type(self, kind: str, t: int) -> list[Anomaly]:
        return [a for a in self.items if a.type == kind and a.active(t)]

    def record(self) -> None:
        dates = self.world.context.dates
        for a in self.items:
            self.world.records.add(
                "ground_truth_anomalies",
                anomaly_id=a.anomaly_id,
                type=a.type,
                start_date=dates[a.start],
                end_date=dates[a.end],
                entity_type=a.entity_type,
                entity_id=a.entity_id,
                magnitude=a.magnitude,
                description=a.description,
            )

    def _windows(
        self, kind: str, count: int, duration: tuple[int, int], need_open: bool = False
    ) -> list[tuple[int, int]]:
        """Fenêtres sans chevauchement entre anomalies de même type."""
        context = self.world.context
        margin = self.world.config.anomaly_effects.margin_days
        taken: list[tuple[int, int]] = []
        for _ in range(count):
            for _attempt in range(1000):
                days = int(self._rng.integers(duration[0], duration[1] + 1))
                high = context.n_days - margin - days
                if high <= margin:
                    raise ValueError(f"horizon trop court pour injecter l'anomalie {kind}")
                start = int(self._rng.integers(margin, high))
                end = start + days - 1
                if need_open and not context.is_open[start : end + 1].all():
                    continue
                if all(end < s or start > e for s, e in taken):
                    taken.append((start, end))
                    break
            else:
                raise ValueError(f"impossible de placer toutes les anomalies {kind}")
        return taken

    def _add(
        self,
        kind: str,
        window: tuple[int, int],
        entity_type: str,
        entity_id: str,
        entity_index: int,
        parameter: float,
        magnitude: float = 0.0,
        description: str = "",
    ) -> None:
        self.items.append(
            Anomaly(
                f"ANO-{len(self.items) + 1:04d}",
                kind,
                window[0],
                window[1],
                entity_type,
                entity_id,
                entity_index,
                parameter,
                magnitude,
                description,
            )
        )

    def _uniform(self, bounds: tuple[float, float]) -> float:
        return float(self._rng.uniform(*bounds))

    def _plan_expense_fraud(self) -> None:
        config = self.world.config
        effects = config.anomaly_effects
        departments = self.world.entities.departments["department_id"].tolist()
        kind = "expense_fraud"
        for window in self._windows(
            kind, config.anomalies.expense_fraud, effects.expense_fraud_days
        ):
            index = int(self._rng.integers(len(departments)))
            multiplier = self._uniform(effects.expense_fraud_multiplier)
            self._add(kind, window, "cost_center", departments[index], index, multiplier)

    def _plan_outages(self) -> None:
        config = self.world.config
        effects = config.anomaly_effects
        kind = "machine_or_system_outage"
        for window in self._windows(
            kind, config.anomalies.machine_or_system_outage, effects.outage_days, need_open=True
        ):
            index = int(self._rng.integers(config.sites))
            factor = self._uniform(effects.outage_capacity_factor)
            self._add(
                kind,
                window,
                "site",
                self.world.entities.sites["site_id"].iloc[index],
                index,
                factor,
                1 - factor,
                f"Capacité réduite à {factor:.0%}",
            )

    def _plan_absenteeism(self) -> None:
        config = self.world.config
        effects = config.anomaly_effects
        # Équipes site × service les plus nombreuses, pour un effet mesurable.
        teams = (
            self.world.entities.employees.groupby(["site_id", "department_id"])
            .size()
            .sort_values(ascending=False, kind="stable")
        )
        candidates = list(teams.index[: max(1, len(teams) // 2)])
        kind = "abnormal_absenteeism"
        for window in self._windows(
            kind, config.anomalies.abnormal_absenteeism, effects.absenteeism_days
        ):
            site, department = candidates[int(self._rng.integers(len(candidates)))]
            rate = self._uniform(effects.absenteeism_rate)
            self._add(
                kind,
                window,
                "site_department",
                f"{site}/{department}",
                0,
                rate,
                rate,
                f"Probabilité d'absence portée à {rate:.0%}",
            )

    def _plan_stock_errors(self) -> None:
        config = self.world.config
        effects = config.anomaly_effects
        kind = "stock_error"
        for window in self._windows(kind, config.anomalies.stock_error, (1, 1)):
            # Le produit touché est choisi le jour même, parmi le stock disponible.
            site = int(self._rng.integers(config.sites))
            fraction = self._uniform(effects.stock_error_fraction)
            self._add(kind, window, "product_site", "", site, fraction)
            self.items[-1].rank = int(self._rng.integers(min(20, config.products)))

    def _plan_supplier_delays(self) -> None:
        config = self.world.config
        effects = config.anomaly_effects
        # Fournisseurs ayant le plus de produits : ils reçoivent souvent des commandes.
        ids = self.world.entities.suppliers["supplier_id"].tolist()
        by_supplier = self.world.entities.products["supplier_id"].value_counts().to_dict()
        ranked = sorted(by_supplier, key=lambda s: (-by_supplier[s], s))
        pool = ranked[: max(1, len(ranked) // 2)]
        kind = "supplier_delay"
        for window in self._windows(
            kind, config.anomalies.supplier_delay, effects.supplier_delay_days
        ):
            supplier = pool[int(self._rng.integers(len(pool)))]
            factor = self._uniform(effects.supplier_delay_multiplier)
            self._add(
                kind,
                window,
                "supplier",
                supplier,
                ids.index(supplier),
                factor,
                factor,
                f"Délais de livraison multipliés par {factor:.1f}",
            )

    def _plan_churn(self) -> None:
        config = self.world.config
        count = config.anomalies.customer_churn
        customers = self.world.entities.customers
        volume = (customers["purchase_weight"] * customers["purchase_probability"]).to_numpy()
        share_of_top = config.anomaly_effects.churn_top_customer_share
        top_count = max(count, int(len(volume) * share_of_top))
        top = np.argsort(-volume, kind="stable")[:top_count]
        n_days = self.world.context.n_days
        for index in self._rng.choice(top, count, replace=False).tolist():
            start = int(self._rng.integers(n_days // 4, max(n_days // 4 + 1, 3 * n_days // 4)))
            share = float(volume[index] / volume.sum())
            self._add(
                "customer_churn",
                (start, n_days - 1),
                "customer",
                customers["customer_id"].iloc[index],
                index,
                share,
                share,
                f"Client important ({share:.2%} du volume attendu) cessant d'acheter",
            )
