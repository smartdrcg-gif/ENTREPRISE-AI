"""Chocs de scénario décidés par la configuration (ce ne sont pas des anomalies à détecter).

Le choc de change est traité dans le contexte (economy.fx_shocks).
"""

import numpy as np

from .config import CustomerLoss, SupplierDisruption
from .world import World


class Scenarios:
    def __init__(self, world: World) -> None:
        context = world.context
        n_suppliers = world.config.suppliers
        customers = world.entities.customers
        volume = (customers["purchase_weight"] * customers["purchase_probability"]).to_numpy()
        ranking = np.argsort(-volume, kind="stable")

        self.lead_time_factor = np.ones((context.n_days, n_suppliers))
        self.customer_lost_from = np.full(len(customers), context.n_days)
        for scenario in world.config.scenarios:
            start = context.index_of(scenario.date)
            if start is None:
                raise ValueError(f"scénario hors de l'horizon : {scenario.date}")
            if isinstance(scenario, SupplierDisruption):
                if scenario.supplier_index > n_suppliers:
                    raise ValueError("supplier_index dépasse le nombre de fournisseurs")
                window = slice(start, start + scenario.days)
                column = scenario.supplier_index - 1
                self.lead_time_factor[window, column] *= scenario.lead_time_multiplier
            elif isinstance(scenario, CustomerLoss):
                if scenario.customer_rank > len(customers):
                    raise ValueError("customer_rank dépasse le nombre de clients")
                self.customer_lost_from[ranking[scenario.customer_rank - 1]] = start
