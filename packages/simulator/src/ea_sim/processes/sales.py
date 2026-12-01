"""Ventes : limitées par le stock et la capacité du site, réparties entre les acheteurs."""

import numpy as np

from ..anomalies import AnomalyPlan
from ..rng import stream
from ..world import World
from .accounting import Ledger
from .inventory import InventoryProcess
from .receivables import ReceivablesProcess


class SalesProcess:
    def __init__(
        self,
        world: World,
        ledger: Ledger,
        inventory: InventoryProcess,
        receivables: ReceivablesProcess,
    ) -> None:
        self.world = world
        self.ledger = ledger
        self.inventory = inventory
        self.receivables = receivables
        config = world.config
        rng = stream(config.seed, "allocation")
        self.allocation = rng.random((world.context.n_days, config.sites, config.products))
        customers = world.entities.customers
        self.customer_ids = customers["customer_id"].to_numpy()
        self.currency = customers["currency"].to_numpy()
        self.weight = customers["purchase_weight"].to_numpy()
        self.turnover_usd = 0.0  # cumul depuis le dernier relevé

    def step(
        self,
        t: int,
        demand: np.ndarray,
        buyers: list[np.ndarray],
        price_usd: np.ndarray,
        plan: AnomalyPlan,
    ) -> np.ndarray:
        """Vend ce qui peut l'être et retourne les unités vendues par site."""
        day = self.world.context.dates[t]
        n_sites = self.world.config.sites
        capacity = np.ones(n_sites)
        for anomaly in plan.of_type("machine_or_system_outage", t):
            capacity[anomaly.entity_index] = anomaly.parameter

        units = np.zeros(n_sites, dtype=int)
        for site in range(n_sites):
            wanted = demand[site]
            servable = np.floor(wanted * capacity[site]).astype(int)
            sold = np.minimum(servable, self.inventory.stock[site])
            self._record_lost(t, site, wanted, servable, sold)
            products = np.flatnonzero(sold)
            if not len(products):
                continue
            units[site] = sold.sum()
            here = buyers[site]
            cumulative = np.cumsum(self.weight[here])
            draws = self.allocation[t, site, products] * cumulative[-1]
            picks = np.searchsorted(cumulative, draws, side="right")
            chosen = here[np.minimum(picks, len(here) - 1)]
            for customer in np.unique(chosen).tolist():
                self._order(t, site, customer, products[chosen == customer], sold, price_usd)
            self.inventory.move(t, site, products, -sold[products], "sale")
            cost = float((sold * self.inventory.cost).sum())
            self.ledger.simple(
                day,
                "STK",
                f"{self.inventory.site_ids[site]}/{day.date()}",
                "Coût des marchandises vendues",
                "6031",
                "311",
                cost,
            )
        return units

    def _record_lost(
        self, t: int, site: int, wanted: np.ndarray, servable: np.ndarray, sold: np.ndarray
    ) -> None:
        for product in np.flatnonzero(wanted > sold).tolist():
            for reason, quantity in (
                ("capacity", int(wanted[product] - servable[product])),
                ("stockout", int(servable[product] - sold[product])),
            ):
                if quantity:
                    self.world.records.add(
                        "lost_sales",
                        date=self.world.context.dates[t],
                        site_id=self.inventory.site_ids[site],
                        product_id=self.inventory.product_ids[product],
                        demand_quantity=int(wanted[product]),
                        lost_quantity=quantity,
                        reason=reason,
                    )

    def _order(
        self,
        t: int,
        site: int,
        customer: int,
        products: np.ndarray,
        sold: np.ndarray,
        price_usd: np.ndarray,
    ) -> None:
        world = self.world
        day = world.context.dates[t]
        currency = str(self.currency[customer])
        rate = 1.0 if currency == "USD" else float(world.context.fx[t])
        order_id = world.new_id("SO")
        total = 0.0
        for number, product in enumerate(products.tolist(), start=1):
            quantity = int(sold[product])
            unit = round(float(price_usd[product]) * rate, 2)
            amount = round(unit * quantity, 2)
            total += amount
            world.records.add(
                "sales_lines",
                order_id=order_id,
                line_no=number,
                date=day,
                site_id=self.inventory.site_ids[site],
                product_id=self.inventory.product_ids[product],
                quantity=quantity,
                unit_price_original=unit,
                amount_original=amount,
                currency=currency,
                fx_rate=rate,
                amount_usd=amount / rate,
            )
        total = round(total, 2)
        self.turnover_usd += total / rate
        world.records.add(
            "sales_orders",
            order_id=order_id,
            date=day,
            site_id=self.inventory.site_ids[site],
            customer_id=self.customer_ids[customer],
            amount_original=total,
            currency=currency,
            fx_rate=rate,
            amount_usd=total / rate,
        )
        self.receivables.invoice(t, order_id, customer, total, currency, rate)
