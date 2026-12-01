"""Paie mensuelle : salaires de base, heures supplémentaires, cotisations et retenues."""

from ..world import World
from .accounting import Ledger, Line
from .treasury import Money, Treasury
from .workforce import WorkforceProcess


class PayrollProcess:
    def __init__(
        self, world: World, ledger: Ledger, treasury: Treasury, workforce: WorkforceProcess
    ) -> None:
        self.world = world
        self.ledger = ledger
        self.treasury = treasury
        self.workforce = workforce
        # Cotisations et impôt de la dernière paie, en USD, à verser le mois suivant.
        self.social_due: list[tuple[str, str, float]] = []

    def step(self, t: int) -> None:
        world = self.world
        day = world.context.dates[t]
        if day.day == world.config.payroll.contributions_payment_day:
            for category, account, amount_usd in self.social_due:
                money = self.treasury.money(t, "USD", amount_usd)
                self.treasury.pay_expense(t, category, account, money)
            self.social_due = []
        if world.context.is_month_end[t]:
            self._run(t)

    def _run(self, t: int) -> None:
        social = tax = 0.0
        for index, employee in enumerate(self.world.entities.employees.itertuples()):
            employee_social, income_tax, employer = self._pay_employee(t, index, employee)
            social += employee_social.amount_usd + employer.amount_usd
            tax += income_tax.amount_usd
        self.social_due = [
            ("social_contributions", "431", social),
            ("income_tax", "447", tax),
        ]
        self.workforce.month_overtime[:] = 0

    def _pay_employee(self, t: int, index: int, employee) -> tuple[Money, Money, Money]:
        world = self.world
        work = world.config.workforce
        rates = world.config.payroll
        treasury = self.treasury
        day = world.context.dates[t]
        period = f"{day.year}-{day.month:02d}"
        currency = employee.salary_currency

        base = treasury.from_usd(t, currency, employee.base_salary_usd)
        hours = float(self.workforce.month_overtime[index])
        hourly = employee.base_salary_usd / work.monthly_hours
        extra = treasury.from_usd(t, currency, hours * hourly * work.overtime_cost_multiplier)
        gross = treasury.money(t, currency, base.amount_original + extra.amount_original)
        employee_social = treasury.money(
            t, currency, gross.amount_original * rates.employee_social_rate
        )
        taxable = gross.amount_original - employee_social.amount_original
        income_tax = treasury.money(t, currency, taxable * rates.income_tax_rate)
        employer = treasury.money(t, currency, gross.amount_original * rates.employer_social_rate)
        net = treasury.money(t, currency, taxable - income_tax.amount_original)

        lines = [("earning", "gross_base", base, 0.0)]
        if extra.amount_original:
            lines.append(("earning", "gross_overtime", extra, hours))
        lines += [
            ("deduction", "employee_social", employee_social, 0.0),
            ("deduction", "income_tax", income_tax, 0.0),
            ("employer_charge", "employer_social", employer, 0.0),
        ]
        for kind, line_type, money, worked in lines:
            world.records.add(
                "payroll_lines",
                period=period,
                date=day,
                employee_id=employee.employee_id,
                department_id=employee.department_id,
                line_type=line_type,
                kind=kind,
                hours=worked,
                **money._asdict(),
            )

        # Montants comptabilisés à partir des mêmes valeurs en devise d'origine.
        net_usd = gross.amount_usd - employee_social.amount_usd - income_tax.amount_usd
        self.ledger.post(
            day,
            "PAI",
            f"{period}/{employee.employee_id}",
            "Salaire",
            [
                Line("661", debit=gross.amount_usd),
                Line("421", credit=net_usd),
                Line("431", credit=employee_social.amount_usd),
                Line("447", credit=income_tax.amount_usd),
                Line("664", debit=employer.amount_usd),
                Line("431", credit=employer.amount_usd),
            ],
        )
        payment_id = treasury.move(
            t, "out", "payroll", net, "bank",
            reference=period, counterparty=employee.employee_id,
            cost_center=employee.department_id,
        )  # fmt: skip
        self.ledger.post(
            day,
            "TRE",
            payment_id,
            "Paiement du salaire net",
            [
                Line("421", net_usd, 0.0, currency, net.amount_original, net.fx_rate),
                Line("521", 0.0, net_usd, currency, net.amount_original, net.fx_rate),
            ],
        )
        return employee_social, income_tax, employer
