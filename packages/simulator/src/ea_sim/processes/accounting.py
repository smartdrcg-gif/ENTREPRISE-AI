"""Comptabilité en partie double, comptes SYSCOHADA simplifiés.

Les montants sont comptabilisés en USD (devise de reporting). Aucune
réévaluation de clôture des soldes en CDF n'est faite dans cette version.
"""

from dataclasses import dataclass

import pandas as pd

from ..world import World

ACCOUNTS = {
    "101": "Capital",
    "311": "Marchandises",
    "401": "Fournisseurs",
    "411": "Clients",
    "421": "Personnel, rémunérations dues",
    "431": "Sécurité sociale",
    "447": "État, impôts retenus à la source",
    "448": "État, autres impôts et taxes",
    "521": "Banques",
    "552": "Monnaie électronique (mobile money)",
    "571": "Caisse",
    "601": "Achats de marchandises",
    "6031": "Variation des stocks de marchandises",
    "605": "Autres achats (énergie, carburant, fournitures)",
    "622": "Locations et charges locatives",
    "628": "Frais divers de services extérieurs",
    "646": "Impôts et taxes",
    "651": "Pertes sur créances clients",
    "661": "Rémunérations du personnel",
    "664": "Charges sociales",
    "676": "Pertes de change",
    "701": "Ventes de marchandises",
    "776": "Gains de change",
}

CASH_ACCOUNT = {
    "cash": "571",
    "bank": "521",
    "mpesa": "552",
    "orange_money": "552",
    "airtel_money": "552",
}


@dataclass(frozen=True)
class Line:
    account: str
    debit: float = 0.0  # USD
    credit: float = 0.0  # USD
    currency: str = "USD"
    amount_original: float | None = None
    fx_rate: float = 1.0


class Ledger:
    def __init__(self, world: World) -> None:
        self.world = world

    def post(
        self, day: pd.Timestamp, journal: str, reference: str, label: str, lines: list[Line]
    ) -> None:
        lines = [line for line in lines if line.debit or line.credit]
        if not lines:
            return
        gap = sum(line.debit for line in lines) - sum(line.credit for line in lines)
        if abs(gap) > 0.005:
            raise ValueError(f"écriture déséquilibrée ({gap:.4f} USD) : {label}")
        records = self.world.records
        entry_id = self.world.new_id("JE")
        records.add(
            "journal_entries",
            entry_id=entry_id,
            date=day,
            journal=journal,
            reference=reference,
            label=label,
        )
        for number, line in enumerate(lines, start=1):
            amount_usd = line.debit or line.credit
            original = amount_usd if line.amount_original is None else line.amount_original
            records.add(
                "entry_lines",
                entry_id=entry_id,
                line_no=number,
                date=day,
                account_code=line.account,
                account_label=ACCOUNTS[line.account],
                debit_usd=line.debit,
                credit_usd=line.credit,
                amount_original=original,
                currency=line.currency,
                fx_rate=line.fx_rate,
                amount_usd=amount_usd,
            )

    def simple(
        self,
        day: pd.Timestamp,
        journal: str,
        reference: str,
        label: str,
        debit: str,
        credit: str,
        amount_usd: float,
    ) -> None:
        """Écriture à deux lignes ; un montant négatif inverse le sens."""
        if amount_usd < 0:
            debit, credit, amount_usd = credit, debit, -amount_usd
        self.post(
            day,
            journal,
            reference,
            label,
            [Line(debit, debit=amount_usd), Line(credit, credit=amount_usd)],
        )
