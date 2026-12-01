"""Boucle de simulation journalière, dans l'ordre de la chaîne causale."""

from dataclasses import dataclass

import pandas as pd

from .anomalies import AnomalyPlan
from .config import SimulationConfig
from .context import Context, build_context
from .entities import build_entities
from .processes.accounting import Ledger
from .processes.demand import DemandProcess
from .processes.expenses import ExpensesProcess
from .processes.inventory import InventoryProcess
from .processes.payroll import PayrollProcess
from .processes.purchasing import PurchasingProcess
from .processes.receivables import ReceivablesProcess
from .processes.sales import SalesProcess
from .processes.treasury import Treasury
from .processes.workforce import WorkforceProcess
from .scenarios import Scenarios
from .schema import to_frames
from .world import World


@dataclass(frozen=True)
class SimulationResult:
    config: SimulationConfig
    tables: dict[str, pd.DataFrame]


def simulate(config: SimulationConfig) -> SimulationResult:
    context = build_context(config)
    world = World(config, context, build_entities(config))
    plan = AnomalyPlan(world)
    scenarios = Scenarios(world)

    ledger = Ledger(world)
    treasury = Treasury(world, ledger)
    demand = DemandProcess(world, plan, scenarios)
    inventory = InventoryProcess(world, ledger, demand.base)
    treasury.open_books(inventory.value_usd)
    receivables = ReceivablesProcess(world, ledger, treasury)
    sales = SalesProcess(world, ledger, inventory, receivables)
    purchasing = PurchasingProcess(world, ledger, treasury, inventory, scenarios, demand.base)
    workforce = WorkforceProcess(world)
    payroll = PayrollProcess(world, ledger, treasury, workforce)
    expenses = ExpensesProcess(world, ledger, treasury)

    for t in range(context.n_days):
        # 1-2. Contexte (précalculé) et demande
        wanted, buyers = demand.step(t)
        # 3. Ventes et facturation
        units = sales.step(t, wanted, buyers, demand.unit_price_usd(t), plan)
        # 4. Stock : réceptions, inventaires, nouvelles commandes
        purchasing.receive(t)
        inventory.count(t, plan)
        purchasing.reorder(t, wanted, plan)
        # 5-7. Charge, présence, heures supplémentaires
        workforce.step(t, units, plan)
        # 9. Encaissements
        receivables.step(t)
        # 8 et 10. Paie et décaissements
        payroll.step(t)
        purchasing.pay(t)
        expenses.pay_tax(t)
        expenses.step(t, plan)
        if context.is_month_end[t]:
            expenses.accrue_tax(t, sales.turnover_usd)
            sales.turnover_usd = 0.0
        # 11. Trésorerie (la comptabilité, étape 12, est écrite au fil des flux)
        treasury.sweep(t)
        treasury.close_day(t)

    plan.record()
    return SimulationResult(config, _assemble(world, context))


def _assemble(world: World, context: Context) -> dict[str, pd.DataFrame]:
    tables = world.entities.tables()
    tables["fx_rates"] = pd.DataFrame(
        {
            "date": context.dates,
            "base_currency": "USD",
            "quote_currency": "CDF",
            "rate": context.fx,
        }
    )
    tables |= to_frames(world.records)
    tenant = world.config.tenant_id
    result = {}
    for name, frame in tables.items():
        frame = frame.copy()
        frame.insert(0, "tenant_id", tenant)
        result[name] = frame
    return result
