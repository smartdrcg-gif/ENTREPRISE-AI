"""Backtest walk-forward générique : on ne découpe jamais au hasard.

Pour chaque fenêtre, de début `cutoff` :
- apprentissage : lignes dont la cible est observée au plus tard à `cutoff` ;
- évaluation : prévisions émises depuis une origine située dans la fenêtre.

Les premières fenêtres servent à choisir le modèle et à calibrer les
intervalles ; les dernières, jamais utilisées pour choisir, donnent le test.
"""

from collections.abc import Iterator
from dataclasses import dataclass

import pandas as pd

from .config import Backtest, LearningConfig
from .dataset import Dataset
from .models import FittedModel

# Apprentissage minimal avant la première fenêtre.
MIN_TRAINING_ORIGINS = 60


@dataclass(frozen=True)
class Fold:
    number: int
    cutoff: pd.Timestamp
    end: pd.Timestamp  # première origine exclue
    split: str  # "validation" ou "test"


def make_folds(frame: pd.DataFrame, backtest: Backtest) -> list[Fold]:
    """Fenêtres consécutives, la dernière gardant le plus long horizon observable."""
    last_target = frame["target"].max()
    longest = int(frame["horizon"].max())
    length = pd.Timedelta(days=backtest.fold_days)
    end = last_target - pd.Timedelta(days=longest - 1)
    first_cutoff = end - backtest.folds * length
    history = frame.loc[frame["target"] <= first_cutoff, "origin"].nunique()
    if history < min(MIN_TRAINING_ORIGINS, frame["origin"].nunique() // 4):
        raise ValueError(
            "historique trop court pour ce backtest : réduire folds, fold_days ou les horizons"
        )
    return [
        Fold(
            number=k,
            cutoff=first_cutoff + k * length,
            end=first_cutoff + (k + 1) * length,
            split="validation" if k < backtest.validation_folds else "test",
        )
        for k in range(backtest.folds)
    ]


def split(frame: pd.DataFrame, folds: list[Fold]) -> Iterator[tuple[Fold, pd.Series, pd.Series]]:
    first_test = next(f.cutoff for f in folds if f.split == "test")
    for fold in folds:
        train = frame["target"] <= fold.cutoff
        test = (frame["origin"] >= fold.cutoff) & (frame["origin"] < fold.end)
        if fold.split == "validation":
            # Le choix du modèle ne doit voir aucune observation de la période de test.
            test &= frame["target"] <= first_test
        yield fold, train, test


def run(dataset: Dataset, config: LearningConfig) -> tuple[pd.DataFrame, list[Fold]]:
    """Prévisions hors échantillon de chaque référence et candidat."""
    frame = dataset.frame
    # Toutes les méthodes sont comparées sur les mêmes lignes.
    comparable = frame[[c.column for c in dataset.baselines]].notna().all(axis=1)
    folds = make_folds(frame, config.backtest)
    keep = ["series_id", "origin", "target", "horizon", "y"]
    if dataset.scale_column:
        keep.append(dataset.scale_column)
    results = []
    for fold, train, test in split(frame, folds):
        training, evaluation = frame[train], frame[test & comparable]
        if training.empty or evaluation.empty:
            raise ValueError(f"fenêtre {fold.number} sans données")
        output = evaluation[keep].assign(fold=fold.number, split=fold.split)
        for candidate in dataset.baselines + dataset.candidates:
            model = FittedModel(candidate, dataset, config).fit(training)
            output[candidate.name] = model.predict(evaluation)
        results.append(output)
    return pd.concat(results, ignore_index=True), folds
