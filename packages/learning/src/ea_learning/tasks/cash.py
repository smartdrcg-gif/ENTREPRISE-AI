"""AI-FIN-001 : trésorerie consolidée en USD à J+30, J+60 et J+90.

D'abord une décomposition comptable des flux attendus, calculée avec ce qui est
connu à l'origine ; le modèle appris ne prédit que l'écart restant.
"""

import numpy as np
import pandas as pd

from ..config import LearningConfig
from ..dataset import Candidate, Dataset
from ..features import calendar_features
from ..source import Source

WARMUP_DAYS = 120
MAX_AGE = 400

COMPONENTS = (
    "receipts_open_invoices",
    "receipts_new_sales",
    "payments_received_goods",
    "payments_open_orders",
    "payments_new_purchases",
    "payroll",
    "contributions",
    "other_expenses",
)
_OUTFLOWS = COMPONENTS[2:]


def _day_index(dates: pd.Series, start: pd.Timestamp) -> np.ndarray:
    return (dates - start).dt.days.to_numpy()


def _by_day(index: np.ndarray, values: np.ndarray, n_days: int) -> np.ndarray:
    return np.bincount(index, weights=values, minlength=n_days)[:n_days]


def collection_curve(age: np.ndarray, paid: np.ndarray, amount: np.ndarray) -> np.ndarray:
    """Part (en montant) encaissée au plus tard à chaque âge, estimateur de Kaplan-Meier.

    `age` : délai de paiement, ou ancienneté d'une facture encore ouverte (censurée).
    """
    age = np.minimum(age, MAX_AGE)
    events = np.bincount(age[paid], weights=amount[paid], minlength=MAX_AGE + 1)
    leaving = np.bincount(age, weights=amount, minlength=MAX_AGE + 1)
    at_risk = np.cumsum(leaving[::-1])[::-1]
    hazard = np.divide(events, at_risk, out=np.zeros_like(events), where=at_risk > 0)
    return 1 - np.cumprod(1 - np.clip(hazard, 0, 1))


class _Ledger:
    """Les flux passés, indexés par jour, pour calculer la décomposition à une origine."""

    def __init__(self, source: Source) -> None:
        self.days = source.days
        start = self.days[0]
        n = len(self.days)
        payments = source["payment"]
        out = payments[payments["direction"] == "out"]

        # Factures : jour d'émission, jour de paiement (n = pas encore payée), perte.
        invoices = source["invoice"]
        receipts = payments[payments["category"] == "customer_receipt"]
        paid_on = receipts.set_index("reference_id")["date"]
        lost_on = source["write_off"].set_index("invoice_id")["date"]
        self.invoice_day = _day_index(invoices["date"], start)
        self.invoice_amount = invoices["amount_usd"].to_numpy()
        self.invoice_paid = self._optional_day(invoices["invoice_id"].map(paid_on), start, n)
        self.invoice_lost = self._optional_day(invoices["invoice_id"].map(lost_on), start, n)
        self.sales = _by_day(self.invoice_day, self.invoice_amount, n)

        # Réceptions : jour de réception, échéance, jour de paiement.
        goods = source["goods_receipt"]
        terms = source["supplier"].set_index("supplier_id")["payment_terms_days"]
        receipt = goods.groupby("receipt_id").agg(
            date=("date", "first"),
            supplier_id=("supplier_id", "first"),
            order_id=("purchase_order_id", "first"),
            amount=("amount_usd", "sum"),
        )
        settled = out[out["category"] == "supplier_payment"].set_index("reference_id")["date"]
        self.receipt_day = _day_index(receipt["date"], start)
        self.receipt_amount = receipt["amount"].to_numpy()
        self.receipt_due = self.receipt_day + receipt["supplier_id"].map(terms).to_numpy(int)
        self.receipt_paid = self._optional_day(
            pd.Series(receipt.index.map(settled), index=receipt.index), start, n
        )

        # Commandes : date promise et conditions de paiement.
        orders = source["purchase_order"]
        arrival = receipt.groupby("order_id")["date"].first()
        self.order_day = _day_index(orders["date"], start)
        self.order_amount = orders["amount_usd"].to_numpy()
        self.order_received = self._optional_day(orders["purchase_order_id"].map(arrival), start, n)
        self.order_expected = _day_index(orders["expected_date"], start)
        self.order_terms = orders["supplier_id"].map(terms).to_numpy(int)
        self.purchases = _by_day(self.order_day, self.order_amount, n)

        def daily(*categories: str) -> np.ndarray:
            rows = out[out["category"].isin(categories)]
            return _by_day(_day_index(rows["date"], start), rows["amount_usd"].to_numpy(), n)

        self.payroll = daily("payroll")
        self.contributions = daily("social_contributions", "income_tax")
        self.other = daily("rent", "energy", "generator_fuel", "operating_expense", "turnover_tax")

    @staticmethod
    def _optional_day(dates: pd.Series, start: pd.Timestamp, never: int) -> np.ndarray:
        days = (pd.to_datetime(dates) - start).dt.days
        return days.fillna(never).to_numpy(int)

    def components(self, origin: int, horizons: list[int]) -> list[dict[str, float]]:
        """Flux attendus entre l'origine (exclue) et chaque horizon (inclus)."""
        known = self.invoice_day <= origin
        paid = known & (self.invoice_paid <= origin)
        age = np.where(paid, self.invoice_paid, origin) - self.invoice_day
        curve = collection_curve(age[known], paid[known], self.invoice_amount[known])
        curve = np.append(curve, np.full(max(horizons), curve[-1]))

        is_open = known & ~paid & ~(self.invoice_lost <= origin)
        open_age = np.minimum(origin - self.invoice_day[is_open], MAX_AGE)
        open_amount = self.invoice_amount[is_open]
        recent_sales = self.sales[origin - 27 : origin + 1].mean()

        unpaid = (self.receipt_day <= origin) & (self.receipt_paid > origin)
        pending = (self.order_day <= origin) & (self.order_received > origin)
        recent_purchases = self.purchases[origin - 89 : origin + 1].mean()
        # Délai moyen observé entre la commande et son paiement.
        closed = (self.order_day <= origin) & (self.order_received <= origin)
        cycle = float(
            np.average(
                self.order_received[closed] - self.order_day[closed] + self.order_terms[closed],
                weights=self.order_amount[closed],
            )
        )

        month = slice(origin - 89, origin + 1)
        monthly_payroll = self.payroll[month].sum() / 3
        monthly_contributions = self.contributions[month].sum() / 3
        daily_other = self.other[month].mean()

        results = []
        for h in horizons:
            conditional = (curve[open_age + h] - curve[open_age]) / np.maximum(
                1 - curve[open_age], 1e-9
            )
            future = pd.date_range(self.days[origin] + pd.Timedelta(days=1), periods=h)
            season = self._season(origin, h)
            results.append(
                {
                    "receipts_open_invoices": float(open_amount @ conditional),
                    "receipts_new_sales": float(recent_sales * season * curve[:h].sum()),
                    "payments_received_goods": float(
                        self.receipt_amount[unpaid & (self.receipt_due <= origin + h)].sum()
                    ),
                    "payments_open_orders": float(
                        self.order_amount[
                            pending
                            & (
                                np.maximum(self.order_expected, origin + 1) + self.order_terms
                                <= origin + h
                            )
                        ].sum()
                    ),
                    "payments_new_purchases": float(
                        recent_purchases * season * max(0.0, h - cycle)
                    ),
                    "payroll": float(monthly_payroll * future.is_month_end.sum()),
                    "contributions": float(monthly_contributions * (future.day == 15).sum()),
                    "other_expenses": float(daily_other * h),
                }
            )
        return results

    def _season(self, origin: int, horizon: int) -> float:
        """Activité attendue par rapport aux 28 derniers jours, d'après l'an passé."""
        then = origin - 364
        if then < 27:
            return 1.0
        before = self.sales[then - 27 : then + 1].mean()
        after = self.sales[then + 1 : then + 1 + horizon].mean()
        return float(np.clip(after / before, 0.7, 1.4)) if before > 0 else 1.0


def build(source: Source, config: LearningConfig, ahead: list[int] | None = None) -> Dataset:
    """`ahead` : horizons à prévoir depuis le dernier jour connu (y est alors vide)."""
    task = config.tasks["cash"]
    ledger = _Ledger(source)
    days = ledger.days
    n = len(days)
    closing = source["cash_position"].groupby("date")["amount_usd"].sum().reindex(days).to_numpy()
    fx = source["fx_rate"].set_index("date")["rate"].reindex(days).to_numpy()
    cdf = source["cash_position"].query("currency == 'CDF'").set_index("date")["amount_usd"]
    cdf = cdf.reindex(days).to_numpy()

    rows = []
    horizons = sorted(ahead or task.horizons)
    origins = [n - 1] if ahead else range(WARMUP_DAYS, n - 1, task.origin_stride)
    for origin in origins:
        for h, parts in zip(horizons, ledger.components(origin, horizons), strict=True):
            if origin + h >= n and not ahead:
                continue
            outflows = sum(parts[name] for name in _OUTFLOWS)
            inflows = parts["receipts_open_invoices"] + parts["receipts_new_sales"]
            rows.append(
                {
                    "series_id": "consolidated",
                    "origin_index": origin,
                    "target_index": origin + h,
                    "horizon": h,
                    "y": closing[origin + h] if origin + h < n else np.nan,
                    "closing": closing[origin],
                    "drift": 2 * closing[origin] - closing[origin - h],
                    "decomposition": closing[origin] + inflows - outflows,
                    **parts,
                    "change_30": closing[origin] - closing[origin - 30],
                    "change_90": closing[origin] - closing[origin - 90],
                    "sales_28": ledger.sales[origin - 27 : origin + 1].sum(),
                    "sales_90": ledger.sales[origin - 89 : origin + 1].sum(),
                    "cdf_share": cdf[origin] / closing[origin] if closing[origin] else 0.0,
                    "fx_change_28": fx[origin] / fx[origin - 28] - 1,
                }
            )
    frame = pd.DataFrame(rows)
    frame.insert(1, "origin", days[frame.pop("origin_index")])
    target = days[0] + pd.to_timedelta(frame.pop("target_index"), unit="D")
    target = pd.DatetimeIndex(target)
    frame.insert(2, "target", target)
    frame = frame.assign(**calendar_features(target, config.calendar.holidays))

    excluded = ("series_id", "origin", "target", "y", "closing", "drift", "decomposition")
    return Dataset(
        code="AI-FIN-001",
        label="Trésorerie consolidée",
        unit="USD",
        frame=frame,
        features=[c for c in frame.columns if c not in excluded],
        baselines=[
            Candidate("solde inchangé", column="closing"),
            Candidate("tendance prolongée", column="drift"),
        ],
        candidates=[
            Candidate("décomposition comptable", column="decomposition"),
            Candidate(
                "décomposition + régression",
                model="ridge",
                params="ridge",
                offset="decomposition",
            ),
            Candidate(
                "décomposition + LightGBM",
                model="lightgbm",
                params="lightgbm_small",
                offset="decomposition",
            ),
        ],
        non_negative=False,
    )
