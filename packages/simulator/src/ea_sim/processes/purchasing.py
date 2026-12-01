"""Réapprovisionnement (politique s, S), réceptions et paiement des fournisseurs."""

from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..anomalies import AnomalyPlan
from ..rng import stream
from ..scenarios import Scenarios
from ..world import World
from .accounting import Ledger
from .inventory import InventoryProcess
from .treasury import Treasury


@dataclass(frozen=True)
class PendingOrder:
    po_id: str
    supplier: int
    site: int
    products: np.ndarray
    quantities: np.ndarray


class PurchasingProcess:
    def __init__(
        self,
        world: World,
        ledger: Ledger,
        treasury: Treasury,
        inventory: InventoryProcess,
        scenarios: Scenarios,
        base_demand: np.ndarray,
    ) -> None:
        self.world = world
        self.ledger = ledger
        self.treasury = treasury
        self.inventory = inventory
        self.scenarios = scenarios
        config = world.config
        suppliers = world.entities.suppliers
        self.supplier_ids = suppliers["supplier_id"].to_numpy()
        self.terms = suppliers["payment_terms_days"].to_numpy()
        self.lead_mean = suppliers["lead_time_mean_days"].to_numpy()
        index = {s: i for i, s in enumerate(self.supplier_ids)}
        self.product_supplier = world.entities.products["supplier_id"].map(index).to_numpy()
        self.on_order = np.zeros((config.sites, config.products), dtype=int)
        window = config.inventory.demand_window_days
        # La demande observée sert d'estimation ; au départ, la demande de référence.
        self.history: deque[np.ndarray] = deque([base_demand] * window, maxlen=window)
        self.lead_noise = stream(config.seed, "lead_times").standard_normal(
            (world.context.n_days, config.sites, config.suppliers)
        )
        self.arrivals: dict[int, list[PendingOrder]] = defaultdict(list)
        self.payables: dict[int, list[tuple[str, str, float]]] = defaultdict(list)

    def receive(self, t: int) -> None:
        """Réceptionne les livraisons du jour."""
        world = self.world
        day = world.context.dates[t]
        for order in self.arrivals.pop(t, []):
            receipt_id = world.new_id("GR")
            supplier_id = self.supplier_ids[order.supplier]
            costs = self.inventory.cost[order.products]
            amounts = np.round(costs * order.quantities, 2)
            total = round(float(amounts.sum()), 2)
            for product, quantity, amount in zip(
                order.products.tolist(), order.quantities.tolist(), amounts.tolist(), strict=True
            ):
                world.records.add(
                    "goods_receipts",
                    receipt_id=receipt_id,
                    purchase_order_id=order.po_id,
                    date=day,
                    supplier_id=supplier_id,
                    site_id=self.inventory.site_ids[order.site],
                    product_id=self.inventory.product_ids[product],
                    quantity=quantity,
                    amount_original=amount,
                    currency="USD",
                    fx_rate=1.0,
                    amount_usd=amount,
                )
            self.inventory.move(
                t, order.site, order.products, order.quantities, "receipt", receipt_id
            )
            self.on_order[order.site, order.products] -= order.quantities
            self.ledger.simple(day, "ACH", receipt_id, "Achat", "601", "401", total)
            self.ledger.simple(day, "STK", receipt_id, "Entrée en stock", "311", "6031", total)
            # Au plus tôt le jour même de la réception.
            due = t + int(self.terms[order.supplier])
            self.payables[due].append((receipt_id, supplier_id, total))

    def reorder(self, t: int, demand: np.ndarray, plan: AnomalyPlan) -> None:
        world = self.world
        inv = world.config.inventory
        if not world.context.is_open[t]:
            return
        self.history.append(demand)
        estimate = np.mean(self.history, axis=0)
        reorder_point = estimate * (self.lead_mean[self.product_supplier] + inv.safety_days)
        order_up_to = reorder_point + estimate * inv.cycle_days
        position = self.inventory.stock + self.on_order
        needed = np.where(position <= reorder_point, np.ceil(order_up_to - position), 0).astype(int)

        delayed = {a.entity_index: a.parameter for a in plan.of_type("supplier_delay", t)}
        for site in range(world.config.sites):
            wanted = np.flatnonzero(needed[site] > 0)
            for supplier in np.unique(self.product_supplier[wanted]).tolist():
                products = wanted[self.product_supplier[wanted] == supplier]
                lead = self.lead_mean[supplier] + (
                    inv.supplier_lead_time_days.std * self.lead_noise[t, site, supplier]
                )
                lead *= self.scenarios.lead_time_factor[t, supplier]
                lead *= delayed.get(supplier, 1.0)
                self._order(
                    t, site, supplier, products, needed[site, products], max(1, round(lead))
                )

    def _order(
        self,
        t: int,
        site: int,
        supplier: int,
        products: np.ndarray,
        quantities: np.ndarray,
        lead: int,
    ) -> None:
        world = self.world
        day = world.context.dates[t]
        po_id = world.new_id("PO")
        total = round(float(np.round(self.inventory.cost[products] * quantities, 2).sum()), 2)
        expected = day + pd.Timedelta(days=max(1, round(float(self.lead_mean[supplier]))))
        world.records.add(
            "purchase_orders",
            purchase_order_id=po_id,
            date=day,
            supplier_id=self.supplier_ids[supplier],
            site_id=self.inventory.site_ids[site],
            line_count=len(products),
            total_quantity=int(quantities.sum()),
            expected_date=expected,
            # Le délai réel n'est connu que si la livraison tombe dans l'horizon.
            lead_time_days=lead if t + lead < world.context.n_days else None,
            amount_original=total,
            currency="USD",
            fx_rate=1.0,
            amount_usd=total,
        )
        lines = zip(products.tolist(), quantities.tolist(), strict=True)
        for number, (product, quantity) in enumerate(lines, start=1):
            amount = round(float(self.inventory.cost[product]) * quantity, 2)
            world.records.add(
                "purchase_lines",
                purchase_order_id=po_id,
                line_no=number,
                product_id=self.inventory.product_ids[product],
                quantity=quantity,
                amount_original=amount,
                currency="USD",
                fx_rate=1.0,
                amount_usd=amount,
            )
        self.on_order[site, products] += quantities
        self.arrivals[t + lead].append(PendingOrder(po_id, supplier, site, products, quantities))

    def pay(self, t: int) -> None:
        for receipt_id, supplier_id, total in self.payables.pop(t, []):
            money = self.treasury.money(t, "USD", total)
            payment_id = self.treasury.move(
                t, "out", "supplier_payment", money, "bank",
                reference=receipt_id, counterparty=supplier_id,
            )  # fmt: skip
            self.ledger.simple(
                self.world.context.dates[t], "TRE", payment_id, "Paiement fournisseur",
                "401", "521", money.amount_usd,
            )  # fmt: skip
