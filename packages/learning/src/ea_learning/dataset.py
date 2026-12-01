"""Un jeu d'apprentissage : une ligne par (origine, série, horizon)."""

from dataclasses import dataclass, field

import pandas as pd

# Colonnes de repérage ; elles ne sont jamais des variables explicatives.
INDEX = ("series_id", "origin", "target", "horizon", "y")


@dataclass(frozen=True)
class Candidate:
    """Un prédicteur à comparer.

    - `column` : une colonne déjà calculée (référence naïve ou règle métier) ;
    - `model` : un modèle appris, éventuellement sur l'écart à la colonne `offset`.
    """

    name: str
    column: str | None = None
    model: str | None = None
    params: str | None = None
    objective: str = "regression"
    offset: str | None = None


@dataclass(frozen=True)
class Dataset:
    code: str
    label: str
    unit: str
    frame: pd.DataFrame
    features: list[str]
    baselines: list[Candidate]
    candidates: list[Candidate]
    non_negative: bool
    categorical: list[str] = field(default_factory=list)
    # Normalise les erreurs des intervalles (séries d'échelles très différentes).
    scale_column: str | None = None
