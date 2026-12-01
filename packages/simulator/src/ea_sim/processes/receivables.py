"""Facturation et encaissements décalés, avec une part de créances irrécouvrables."""

from collections import defaultdict
from dataclasses import dataclass

from ..rng import stream
from ..world import World
from .accounting import CASH_ACCOUNT, Ledger, Line
from .treasury import Money, Treasury


@dataclass(frozen=True)
class OpenInvoice:
    invoice_id: str
    customer_id: str
    channel: str
    money: Money  # montant et taux à la facturation


class ReceivablesProcess:
    def __init__(self, world: World, ledger: Ledger, treasury: Treasury) -> None:
        self.world = world
        self.ledger = ledger
        self.treasury = treasury
        customers = world.entities.customers
        self.customer_ids = customers["customer_id"].to_numpy()
        self.channel = customers["payment_channel"].to_numpy()
        self.slow = customers["is_slow_payer"].to_numpy()
        # Un seul flux, consommé à raison d'un nombre fixe de tirages par facture.
        self.rng = stream(world.config.seed, "receivables")
        self.due: dict[int, list[OpenInvoice]] = defaultdict(list)
        self.write_offs: dict[int, list[OpenInvoice]] = defaultdict(list)

    def invoice(
        self, t: int, order_id: str, customer: int, amount: float, currency: str, rate: float
    ) -> None:
        world = self.world
        pay = world.config.payments
        invoice_id = world.new_id("INV")
        money = Money(amount, currency, rate, amount / rate)
        immediate_draw, bad_draw = self.rng.random(2)
        delay_draw = float(self.rng.standard_normal())
        item = OpenInvoice(
            invoice_id, str(self.customer_ids[customer]), str(self.channel[customer]), money
        )

        if immediate_draw < pay.immediate_payment_share:
            delay = 0
        else:
            mean = pay.dso_days_mean * (pay.slow_customer_factor if self.slow[customer] else 1)
            sigma = pay.dso_days_sigma
            # Loi lognormale dont la moyenne vaut le délai configuré.
            delay = round(mean * 2.718281828459045 ** (sigma * delay_draw - sigma**2 / 2))
        bad = delay > 0 and bad_draw < pay.bad_debt_rate

        day = world.context.dates[t]
        world.records.add(
            "invoices",
            invoice_id=invoice_id,
            order_id=order_id,
            date=day,
            customer_id=item.customer_id,
            **money._asdict(),
        )
        self.ledger.post(
            day,
            "VTE",
            invoice_id,
            "Vente",
            [
                Line("411", money.amount_usd, 0.0, currency, amount, rate),
                Line("701", 0.0, money.amount_usd, currency, amount, rate),
            ],
        )
        if bad:
            self.write_offs[t + pay.write_off_after_days].append(item)
        else:
            self.due[t + delay].append(item)

    def step(self, t: int) -> None:
        for item in self.due.pop(t, []):
            self._collect(t, item)
        for item in self.write_offs.pop(t, []):
            day = self.world.context.dates[t]
            self.world.records.add(
                "write_offs",
                invoice_id=item.invoice_id,
                date=day,
                customer_id=item.customer_id,
                **item.money._asdict(),
            )
            self.ledger.simple(
                day, "OD", item.invoice_id, "Créance irrécouvrable",
                "651", "411", item.money.amount_usd,
            )  # fmt: skip

    def _collect(self, t: int, item: OpenInvoice) -> None:
        """Encaisse au taux du jour ; l'écart avec le taux de facturation est un change."""
        booked = item.money
        received = self.treasury.money(t, booked.currency, booked.amount_original)
        self.treasury.move(
            t, "in", "customer_receipt", received, item.channel,
            reference=item.invoice_id, counterparty=item.customer_id,
        )  # fmt: skip
        gap = received.amount_usd - booked.amount_usd
        lines = [
            Line(
                CASH_ACCOUNT[item.channel], received.amount_usd, 0.0,
                received.currency, received.amount_original, received.fx_rate,
            ),
            Line(
                "411", 0.0, booked.amount_usd,
                booked.currency, booked.amount_original, booked.fx_rate,
            ),
            Line("676", debit=-gap) if gap < 0 else Line("776", credit=gap),
        ]  # fmt: skip
        self.ledger.post(
            self.world.context.dates[t], "TRE", item.invoice_id, "Encaissement client", lines
        )
