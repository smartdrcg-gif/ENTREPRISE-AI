"""Socle des entités canoniques : règles transverses, montants et règles de cohérence.

Un modèle Pydantic est la source unique : le schéma Pandera et le schéma Parquet
en sont dérivés. Une règle s'écrit une fois et doit s'appliquer aussi bien à un
enregistrement qu'à une table (opérateurs `&`, `|`, comparaisons, arithmétique).
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Annotated, Any, ClassVar

from pydantic import AfterValidator, AwareDatetime, BaseModel, ConfigDict, Field, model_validator


def _to_utc(value: datetime) -> datetime:
    return value.astimezone(UTC)


Identifier = Annotated[str, Field(min_length=1)]
TenantId = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]+$")]
CurrencyCode = Annotated[str, Field(pattern=r"^[A-Z]{3}$")]
Timestamp = Annotated[AwareDatetime, AfterValidator(_to_utc)]
Quantity = Annotated[int, Field(ge=0)]
Hours = Annotated[float, Field(ge=0)]
NonNegative = Annotated[float, Field(ge=0)]
Positive = Annotated[float, Field(gt=0)]
Day = date

# Écart toléré sur un montant, en unité monétaire.
TOLERANCE = 0.01


@dataclass(frozen=True)
class Rule:
    """Cohérence entre colonnes ; ignorée si l'une des colonnes citées est vide."""

    name: str
    columns: tuple[str, ...]
    check: Callable[[Any], Any]


class CanonicalRecord(BaseModel):
    """Champs obligatoires de tout enregistrement (SPEC 3.2)."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    table: ClassVar[str]
    key: ClassVar[tuple[str, ...]]
    # colonne -> (table référencée, colonne référencée)
    references: ClassVar[dict[str, tuple[str, str]]] = {}
    rules: ClassVar[tuple[Rule, ...]] = ()

    tenant_id: TenantId
    source_system: Identifier
    source_record_id: Identifier
    schema_version: Identifier
    ingested_at: Timestamp

    @classmethod
    def all_rules(cls) -> list[Rule]:
        """Règles de la classe et de ses parents."""
        found: dict[str, Rule] = {}
        for parent in reversed(cls.__mro__):
            for rule in vars(parent).get("rules", ()):
                found[rule.name] = rule
        return list(found.values())

    @model_validator(mode="after")
    def _apply_rules(self) -> "CanonicalRecord":
        for rule in self.all_rules():
            if any(getattr(self, column) is None for column in rule.columns):
                continue
            if not rule.check(self):
                raise ValueError(f"règle non respectée : {rule.name}")
        return self


class MoneyRecord(CanonicalRecord):
    """Tout montant : valeur d'origine, devise, taux du jour et contre-valeur USD.

    fx_rate = unités de la devise pour 1 USD.
    """

    amount_original: float
    currency: CurrencyCode
    fx_rate: Positive
    amount_usd: float

    rules = (
        Rule(
            "amount_usd = amount_original / fx_rate",
            ("amount_original", "fx_rate", "amount_usd"),
            lambda r: abs(r.amount_usd - r.amount_original / r.fx_rate) <= TOLERANCE,
        ),
        Rule(
            "fx_rate = 1 pour l'USD",
            ("currency", "fx_rate"),
            lambda r: (r.currency != "USD") | (r.fx_rate == 1),
        ),
    )


def ordered_period(start: str, end: str) -> Rule:
    return Rule(
        f"{end} >= {start}",
        (start, end),
        lambda r: getattr(r, end) >= getattr(r, start),
    )
