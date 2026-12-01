"""Intervalles par prédiction conforme, calibrés sur des erreurs passées hors échantillon.

La garantie théorique suppose des observations échangeables, ce qui n'est pas le
cas d'une série temporelle : la couverture est donc mesurée, jamais supposée.
"""

import numpy as np
import pandas as pd


def quantile(scores: np.ndarray, level: float) -> float:
    """Quantile conforme : rang ceil((n + 1) × niveau) parmi les erreurs de calibration."""
    n = len(scores)
    if n == 0:
        raise ValueError("aucune erreur de calibration")
    rank = int(np.ceil((n + 1) * level))
    return float(np.sort(scores)[min(rank, n) - 1])


def scale(frame: pd.DataFrame, column: str | None) -> np.ndarray:
    """Échelle d'une série : les erreurs d'un gros volume sont plus grandes."""
    if column is None:
        return np.ones(len(frame))
    return np.sqrt(np.nan_to_num(frame[column].to_numpy(dtype=float)) + 1)


def bucket(horizons: np.ndarray, limits: list[int]) -> np.ndarray:
    """Groupe d'horizons de chaque ligne (indice dans `limits`)."""
    return np.searchsorted(np.asarray(limits), horizons, side="left")


class Calibration:
    """Une marge par niveau de couverture et par groupe d'horizons."""

    def __init__(
        self,
        history: pd.DataFrame,
        model: str,
        levels: list[float],
        limits: list[int],
        scale_column: str | None,
    ) -> None:
        self.limits = limits
        self.scale_column = scale_column
        score = np.abs(history["y"] - history[model]).to_numpy() / scale(history, scale_column)
        group = bucket(history["horizon"].to_numpy(), limits)
        self.margins: dict[float, np.ndarray] = {}
        for level in levels:
            margins = []
            for k in range(len(limits)):
                # Sans erreur observée à cet horizon, on prend toutes les erreurs.
                selected = score[group == k] if (group == k).any() else score
                margins.append(quantile(selected, level))
            self.margins[level] = np.array(margins)

    def interval(
        self, frame: pd.DataFrame, predicted: np.ndarray, level: float, non_negative: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        group = bucket(frame["horizon"].to_numpy(), self.limits)
        margin = self.margins[level][group] * scale(frame, self.scale_column)
        low, high = predicted - margin, predicted + margin
        if non_negative:
            low = np.clip(low, 0, None)
        return low, high
