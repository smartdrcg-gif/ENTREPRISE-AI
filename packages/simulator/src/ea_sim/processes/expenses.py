"""Charges d'exploitation : loyers, énergie, carburant, dépenses courantes et taxes."""

import numpy as np

from ..anomalies import AnomalyPlan
from ..rng import stream
from ..world import World
from .accounting import Ledger
from .treasury import Treasury


class ExpensesProcess:
    def __init__(self, world: World, ledger: Ledger, treasury: Treasury) -> None:
        self.world = world
        self.ledger = ledger
        self.treasury = treasury
        config = world.config
        days = world.context.n_days
        departments = len(world.entities.departments)
        rng = stream(config.seed, "expenses")
        self.utility_noise = rng.lognormal(0, 0.15, (days, config.sites, 2))
        daily = min(1.0, config.finance.operating_expenses_per_department_per_week / 7)
        self.occurs = rng.random((days, departments)) < daily
        self.size = rng.lognormal(-0.125, 0.5, (days, departments))
        self.fraud_rng = stream(config.seed, "fraud")
        self.tax_due = 0.0

    def step(self, t: int, plan: AnomalyPlan) -> None:
        finance = self.world.config.finance
        day = self.world.context.dates[t]
        sites = self.world.entities.sites
        for site, (site_id, weight) in enumerate(
            zip(sites["site_id"], sites["size_weight"], strict=True)
        ):
            scale = weight * self.world.config.sites
            if day.day == finance.rent_payment_day:
                self._site_cost(t, "rent", "622", finance.rent_usd_per_site * scale, site_id)
            if day.day == finance.energy_payment_day:
                amount = finance.energy_usd_per_site * scale * self.utility_noise[t, site, 0]
                self._site_cost(t, "energy", "605", amount, site_id)
            if self.world.context.weekday[t] == 0:
                weekly = finance.generator_fuel_weekly_usd_per_site * scale
                amount = weekly * self.utility_noise[t, site, 1]
                self._site_cost(t, "generator_fuel", "605", amount, site_id, "cash")

        departments = self.world.entities.departments["department_id"].tolist()
        mean = finance.operating_expense_usd_mean
        for index in np.flatnonzero(self.occurs[t]).tolist():
            self._operating(t, departments[index], mean * self.size[t, index])

        every = self.world.config.anomaly_effects.expense_fraud_every_days
        for anomaly in plan.of_type("expense_fraud", t):
            if (t - anomaly.start) % every:
                continue
            amount = round(float(mean * anomaly.parameter * self.fraud_rng.uniform(0.8, 1.2)), 2)
            # La dépense fictive a la même forme qu'une dépense courante.
            self._operating(t, anomaly.entity_id, amount)
            anomaly.magnitude = round(anomaly.magnitude + amount, 2)
            anomaly.description = f"Dépenses fictives cumulées : {anomaly.magnitude:.2f} USD"

    def pay_tax(self, t: int) -> None:
        day = self.world.context.dates[t]
        if day.day == self.world.config.finance.tax_payment_day and self.tax_due:
            money = self.treasury.money(t, "USD", self.tax_due)
            self.treasury.pay_expense(t, "turnover_tax", "448", money)
            self.tax_due = 0.0

    def accrue_tax(self, t: int, turnover_usd: float) -> None:
        """Constate en fin de mois la taxe (simplifiée) sur le chiffre d'affaires."""
        day = self.world.context.dates[t]
        tax = round(turnover_usd * self.world.config.finance.turnover_tax_rate, 2)
        self.ledger.simple(
            day,
            "OD",
            f"TAX-{day.year}-{day.month:02d}",
            "Taxe sur le chiffre d'affaires (simplifiée)",
            "646",
            "448",
            tax,
        )
        self.tax_due += tax

    def _operating(self, t: int, cost_center: str, amount: float) -> None:
        money = self.treasury.money(t, "USD", amount)
        self.treasury.pay_expense(
            t, "operating_expense", "628", money, "cash", cost_center=cost_center
        )

    def _site_cost(
        self,
        t: int,
        category: str,
        account: str,
        amount: float,
        site_id: str,
        channel: str = "bank",
    ) -> None:
        money = self.treasury.money(t, "USD", amount)
        self.treasury.pay_expense(t, category, account, money, channel, counterparty=site_id)
