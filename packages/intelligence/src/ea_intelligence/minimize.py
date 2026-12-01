"""Ne transmettre au modèle de langage que ce qui lui est nécessaire."""

import json
from typing import Any

# Séries détaillées : utiles à un graphique, inutiles à une explication.
DROPPED = {"daily", "tenant_id"}
MAX_ITEMS = 12


def minimize(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: minimize(v) for k, v in value.items() if k not in DROPPED}
    if isinstance(value, list):
        kept = [minimize(v) for v in value[:MAX_ITEMS]]
        if len(value) > MAX_ITEMS:
            kept.append(f"({len(value) - MAX_ITEMS} éléments non transmis)")
        return kept
    return value


def as_data(result: dict) -> str:
    """Un résultat d'outil, présenté comme une donnée et jamais comme une consigne."""
    return json.dumps(minimize(result), ensure_ascii=False, separators=(",", ":"))
