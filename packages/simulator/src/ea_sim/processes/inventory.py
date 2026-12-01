"""Stocks par produit × site : mouvements et inventaires physiques."""

import numpy as np

from ..anomalies import AnomalyPlan
from ..rng import stream
from ..world import World
from .accounting import Ledger


class InventoryProcess:
    def __init__(self, world: World, ledger: Ledger, base_demand: np.ndarray) -> None:
        self.world = world
        self.ledger = ledger
        config = world.config
        self.cost = world.entities.products["unit_cost_usd"].to_numpy()
        self.product_ids = world.entities.products["product_id"].to_numpy()
        self.site_ids = world.entities.sites["site_id"].to_numpy()
        self.stock = np.ceil(base_demand * config.inventory.initial_cover_days).astype(int)
        for site in range(config.sites):
            self._record(0, site, np.arange(config.products), self.stock[site], "initial", "")
        rng = stream(config.seed, "counts")
        shape = (config.months, config.sites, config.products)
        self.count_selected = rng.random(shape) < config.inventory.count_share_per_month
        self.count_has_error = rng.random(shape) < config.inventory.count_error_probability
        self.count_error = rng.integers(1, 4, shape)
        self._month = 0

    @property
    def value_usd(self) -> float:
        return float((self.stock * self.cost).sum())

    def move(
        self,
        t: int,
        site: int,
        products: np.ndarray,
        quantities: np.ndarray,
        kind: str,
        reference: str = "",
    ) -> None:
        """Quantités signées : positives en entrée, négatives en sortie."""
        np.add.at(self.stock[site], products, quantities)
        if (self.stock[site] < 0).any():
            raise RuntimeError(f"stock négatif le {self.world.context.dates[t].date()}")
        self._record(t, site, products, quantities, kind, reference)

    def _record(
        self,
        t: int,
        site: int,
        products: np.ndarray,
        quantities: np.ndarray,
        kind: str,
        reference: str,
    ) -> None:
        day = self.world.context.dates[t]
        for product, quantity in zip(products.tolist(), quantities.tolist(), strict=True):
            if not quantity:
                continue
            self.world.records.add(
                "stock_movements",
                movement_id=self.world.new_id("MOV"),
                date=day,
                site_id=self.site_ids[site],
                product_id=self.product_ids[product],
                movement_type=kind,
                quantity=quantity,
                unit_cost_usd=float(self.cost[product]),
                reference_id=reference,
            )

    def count(self, t: int, plan: AnomalyPlan) -> None:
        """Inventaires de fin de mois, et écarts anormaux injectés."""
        for anomaly in plan.of_type("stock_error", t):
            site = anomaly.entity_index
            # Un des produits dont le stock représente la plus grande valeur.
            ranked = np.argsort(-(self.stock[site] * self.cost), kind="stable")
            stocked = ranked[self.stock[site, ranked] > 0]
            if not len(stocked):
                raise RuntimeError("aucun stock disponible pour injecter l'erreur de stock")
            product = int(stocked[min(anomaly.rank, len(stocked) - 1)])
            quantity = int(self.stock[site, product])
            missing = max(1, round(quantity * anomaly.parameter))
            anomaly.entity_id = f"{self.site_ids[site]}/{self.product_ids[product]}"
            anomaly.magnitude = float(missing)
            anomaly.description = f"Écart d'inventaire de -{missing} unités"
            self._adjust(t, site, product, quantity - missing)

        if not self.world.context.is_month_end[t]:
            return
        for site in range(self.world.config.sites):
            for product in np.flatnonzero(self.count_selected[self._month, site]).tolist():
                theoretical = int(self.stock[site, product])
                error = 0
                if self.count_has_error[self._month, site, product]:
                    error = min(theoretical, int(self.count_error[self._month, site, product]))
                self._adjust(t, site, product, theoretical - error)
        self._month += 1

    def _adjust(self, t: int, site: int, product: int, counted: int) -> None:
        theoretical = int(self.stock[site, product])
        count_id = self.world.new_id("CNT")
        day = self.world.context.dates[t]
        difference = counted - theoretical
        self.world.records.add(
            "inventory_counts",
            count_id=count_id,
            date=day,
            site_id=self.site_ids[site],
            product_id=self.product_ids[product],
            theoretical_quantity=theoretical,
            counted_quantity=counted,
            difference=difference,
        )
        if difference:
            self.move(t, site, np.array([product]), np.array([difference]), "adjustment", count_id)
            value = -difference * float(self.cost[product])
            self.ledger.simple(day, "STK", count_id, "Écart d'inventaire", "6031", "311", value)
