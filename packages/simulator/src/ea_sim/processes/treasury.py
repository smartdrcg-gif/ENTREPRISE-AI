"""Trésorerie par devise : chaque flux passe par ici, puis la position du jour est close.

Convention de change : fx_rate = unités de la devise pour 1 USD (1 pour l'USD) et
amount_usd = amount_original / fx_rate.
"""

from collections import defaultdict
from typing import NamedTuple

from ..world import World
from .accounting import CASH_ACCOUNT, Ledger, Line

CURRENCIES = ("USD", "CDF")


class Money(NamedTuple):
    amount_original: float
    currency: str
    fx_rate: float
    amount_usd: float


class Treasury:
    def __init__(self, world: World, ledger: Ledger) -> None:
        self.world = world
        self.ledger = ledger
        finance = world.config.finance
        self.balance = {"USD": finance.opening_cash_usd, "CDF": finance.opening_cash_cdf}
        self._previous_usd = {c: self.money(0, c, self.balance[c]).amount_usd for c in CURRENCIES}
        self._flows: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0.0, 0.0])

    def rate(self, t: int, currency: str) -> float:
        return 1.0 if currency == "USD" else float(self.world.context.fx[t])

    def money(self, t: int, currency: str, amount_original: float) -> Money:
        rate = self.rate(t, currency)
        amount = round(float(amount_original), 2)
        return Money(amount, currency, rate, amount / rate)

    def from_usd(self, t: int, currency: str, amount_usd: float) -> Money:
        return self.money(t, currency, amount_usd * self.rate(t, currency))

    def open_books(self, inventory_value_usd: float) -> None:
        """Écriture d'ouverture : trésorerie et stock initiaux apportés en capital."""
        usd = self.money(0, "USD", self.balance["USD"])
        cdf = self.money(0, "CDF", self.balance["CDF"])
        total = usd.amount_usd + cdf.amount_usd + inventory_value_usd
        self.ledger.post(
            self.world.context.dates[0],
            "OUV",
            "OPENING",
            "Bilan d'ouverture",
            [
                Line("521", debit=usd.amount_usd),
                Line("521", cdf.amount_usd, 0.0, "CDF", cdf.amount_original, cdf.fx_rate),
                Line("311", debit=inventory_value_usd),
                Line("101", credit=total),
            ],
        )

    def move(
        self,
        t: int,
        direction: str,
        category: str,
        money: Money,
        channel: str,
        *,
        reference: str = "",
        counterparty: str = "",
        cost_center: str = "",
    ) -> str:
        """Enregistre un encaissement ("in") ou un décaissement ("out")."""
        sign = 1 if direction == "in" else -1
        self.balance[money.currency] += sign * money.amount_original
        flow = self._flows[(money.currency, direction)]
        flow[0] += money.amount_original
        flow[1] += money.amount_usd
        payment_id = self.world.new_id("PAY")
        self.world.records.add(
            "payments",
            payment_id=payment_id,
            date=self.world.context.dates[t],
            direction=direction,
            category=category,
            channel=channel,
            reference_id=reference,
            counterparty_id=counterparty,
            cost_center=cost_center,
            **money._asdict(),
        )
        return payment_id

    def pay_expense(
        self,
        t: int,
        category: str,
        account: str,
        money: Money,
        channel: str = "bank",
        *,
        counterparty: str = "",
        cost_center: str = "",
    ) -> str:
        """Décaissement avec sa contrepartie comptable."""
        payment_id = self.move(
            t, "out", category, money, channel,
            counterparty=counterparty, cost_center=cost_center,
        )  # fmt: skip
        cash_line = Line(
            CASH_ACCOUNT[channel], 0.0, money.amount_usd,
            money.currency, money.amount_original, money.fx_rate,
        )  # fmt: skip
        self.ledger.post(
            self.world.context.dates[t],
            "TRE",
            payment_id,
            category,
            [Line(account, debit=money.amount_usd), cash_line],
        )
        return payment_id

    def sweep(self, t: int) -> None:
        """Change hebdomadaire : l'excédent de CDF est converti en USD.

        Si le solde CDF est devenu négatif, la conversion se fait en sens inverse.
        """
        finance = self.world.config.finance
        if self.world.context.weekday[t] != finance.sweep_weekday:
            return
        balance = self.balance["CDF"]
        if balance > finance.cdf_buffer:
            excess = balance - finance.cdf_buffer
        elif balance < 0:
            excess = balance - finance.cdf_buffer
        else:
            return
        cdf = self.money(t, "CDF", abs(excess))
        usd = self.money(t, "USD", cdf.amount_usd)
        out, into = (cdf, usd) if excess > 0 else (usd, cdf)
        reference = self.move(t, "out", "fx_conversion", out, "bank")
        self.move(t, "in", "fx_conversion", into, "bank", reference=reference)
        value = usd.amount_usd
        self.ledger.post(
            self.world.context.dates[t],
            "TRE",
            reference,
            "Conversion de devises",
            [
                Line("521", value, 0.0, into.currency, into.amount_original, into.fx_rate),
                Line("521", 0.0, value, out.currency, out.amount_original, out.fx_rate),
            ],
        )

    def close_day(self, t: int) -> None:
        for currency in CURRENCIES:
            inflow = self._flows[(currency, "in")]
            outflow = self._flows[(currency, "out")]
            rate = self.rate(t, currency)
            closing = self.balance[currency]
            closing_usd = closing / rate
            revaluation = closing_usd - self._previous_usd[currency] - inflow[1] + outflow[1]
            self.world.records.add(
                "cash_positions",
                date=self.world.context.dates[t],
                currency=currency,
                opening_amount_original=closing - inflow[0] + outflow[0],
                inflows_amount_original=inflow[0],
                outflows_amount_original=outflow[0],
                amount_original=closing,
                fx_rate=rate,
                amount_usd=closing_usd,
                inflows_usd=inflow[1],
                outflows_usd=outflow[1],
                fx_revaluation_usd=revaluation,
            )
            self._previous_usd[currency] = closing_usd
        self._flows.clear()
