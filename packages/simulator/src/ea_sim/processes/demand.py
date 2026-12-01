"""Demande journalière par produit × site, et clients qui se présentent."""

import numpy as np

from ..anomalies import AnomalyPlan
from ..rng import stream
from ..scenarios import Scenarios
from ..world import World


class DemandProcess:
    def __init__(self, world: World, plan: AnomalyPlan, scenarios: Scenarios) -> None:
        self.world = world
        config = world.config
        context = world.context
        n, days = config.products, context.n_days
        sites = world.entities.sites
        popularity = world.entities.products["popularity"].to_numpy()
        # Matrice site × produit ; sa moyenne vaut la valeur configurée.
        self.base = (
            config.demand.mean_daily_units_per_product_site
            * config.sites
            * np.outer(sites["size_weight"].to_numpy(), popularity)
        )

        # Révisions de prix annuelles, tirées d'avance.
        catalog = config.catalog
        rng = stream(config.seed, "prices")
        years = config.months // 12 + 2
        changes = rng.normal(
            catalog.yearly_price_change_mean, catalog.yearly_price_change_std, (years, n)
        )
        changes[0] = 0
        self.price_factor = np.cumprod(1 + changes, axis=0)
        self.base_price = world.entities.products["base_price_usd"].to_numpy()

        rng = stream(config.seed, "demand")
        sigma = config.demand.noise_sigma
        shape = (days, config.sites, n)
        self.noise = np.exp(sigma * rng.standard_normal(shape) - sigma**2 / 2)
        self.rounding = rng.random(shape)

        customers = world.entities.customers
        site_index = {s: i for i, s in enumerate(sites["site_id"])}
        self.customer_site = customers["site_id"].map(site_index).to_numpy()
        self.customer_probability = customers["purchase_probability"].to_numpy()
        self.volume = customers["purchase_weight"].to_numpy() * self.customer_probability
        self.site_volume = np.bincount(self.customer_site, self.volume, config.sites)
        self.visits = stream(config.seed, "visits").random((days, len(customers)))

        self.lost_from = scenarios.customer_lost_from.copy()
        for anomaly in plan.items:
            if anomaly.type == "customer_churn":
                i = anomaly.entity_index
                self.lost_from[i] = min(self.lost_from[i], anomaly.start)

    def unit_price_usd(self, t: int) -> np.ndarray:
        year = self.world.context.dates[t].year - self.world.context.dates[0].year
        return np.round(self.base_price * self.price_factor[year], 2)

    def step(self, t: int) -> tuple[np.ndarray, list[np.ndarray]]:
        """Retourne la demande (site × produit) et les acheteurs potentiels de chaque site."""
        config = self.world.config
        context = self.world.context
        n_sites = config.sites
        if not context.is_open[t]:
            nobody = [np.empty(0, dtype=int) for _ in range(n_sites)]
            return np.zeros((n_sites, config.products), dtype=int), nobody

        active = t < self.lost_from
        active_volume = np.bincount(self.customer_site, self.volume * active, n_sites)
        active_share = active_volume / self.site_volume
        fx_effect = (context.fx[t] / context.fx[0]) ** config.demand.fx_elasticity
        price_ratio = self.unit_price_usd(t) / self.base_price
        price_effect = price_ratio**config.demand.price_elasticity
        expected = (
            self.base
            * context.demand_calendar[t]
            * fx_effect
            * price_effect
            * active_share[:, None]
            * self.noise[t]
        )
        # Arrondi stochastique : l'espérance est conservée.
        demand = np.floor(expected + self.rounding[t]).astype(int)

        buyers: list[np.ndarray] = []
        visiting = active & (self.visits[t] < self.customer_probability)
        for site in range(n_sites):
            here = np.flatnonzero(visiting & (self.customer_site == site))
            if not len(here):
                # Au moins un acheteur : le client actif au tirage le plus favorable.
                pool = np.flatnonzero(active & (self.customer_site == site))
                if len(pool):
                    here = pool[[np.argmin(self.visits[t, pool])]]
                else:
                    demand[site] = 0
            buyers.append(here)
        return demand, buyers
