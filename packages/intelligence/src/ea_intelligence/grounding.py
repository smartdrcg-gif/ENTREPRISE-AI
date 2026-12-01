"""Contrôle du principe « le modèle de langage ne produit pas de chiffres ».

Chaque nombre d'une réponse doit se retrouver, à l'arrondi près, dans un résultat
d'outil ou dans la question. Le contrôle signale les autres ; il ne prouve pas que
les chiffres retrouvés sont employés à bon escient.
"""

import re
from collections.abc import Iterable
from typing import Any

_DATES = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b")
_SPACE = "[   ]"
# Un nombre non collé à une lettre ou à un tiret (donc pas un identifiant SIT-0001).
_NUMBER = re.compile(
    rf"(?<![\w.,-])-?(?:\d{{1,3}}(?:{_SPACE}\d{{3}})+(?:[.,]\d+)?"
    r"|\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:[.,]\d+)?)(?![\w-])"
)
# Petits entiers courants (numéros de liste, « 4 semaines »).
_FREE_INTEGERS = range(0, 13)


def _readings(text: str) -> list[tuple[float, int]]:
    """Interprétations possibles d'un nombre écrit : (valeur, décimales)."""
    compact = re.sub(_SPACE, "", text)
    candidates = []
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", compact):
        candidates.append(compact.replace(",", ""))
    if compact.count(",") <= 1 and not ("," in compact and "." in compact):
        candidates.append(compact.replace(",", "."))
    readings = []
    for candidate in candidates:
        decimals = len(candidate.split(".")[1]) if "." in candidate else 0
        readings.append((float(candidate), decimals))
    return readings


def _known_numbers(value: Any) -> Iterable[float]:
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        yield float(value)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _known_numbers(item)
    elif isinstance(value, list):
        for item in value:
            yield from _known_numbers(item)
    elif isinstance(value, str):
        for match in _NUMBER.finditer(_DATES.sub(" ", value)):
            for number, _ in _readings(match.group()):
                yield number


def _matches(number: float, decimals: int, known: list[float]) -> bool:
    for value in known:
        # Le signe est souvent porté par les mots (« une baisse de 3 % »).
        for candidate in (abs(value), value):
            if abs(round(candidate, decimals) - number) < 10 ** -(decimals + 3):
                return True
        # Arrondi courant des grands montants : « environ 505 000 ».
        if abs(number) >= 1000 and abs(abs(value) - abs(number)) <= 0.005 * abs(number):
            return True
    return False


def unverified_numbers(answer: str, sources: list[Any]) -> list[str]:
    known = [number for source in sources for number in _known_numbers(source)]
    missing = []
    for match in _NUMBER.finditer(_DATES.sub(" ", answer)):
        readings = _readings(match.group())
        if any(d == 0 and v in _FREE_INTEGERS for v, d in readings):
            continue
        if not any(_matches(v, d, known) for v, d in readings):
            missing.append(match.group())
    return list(dict.fromkeys(missing))
