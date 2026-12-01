"""Mesures d'erreur de prévision (SPEC 5.3)."""

import numpy as np


def scores(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """MAE, RMSE, WAPE et biais ; le biais est positif quand on surestime."""
    actual = np.asarray(actual, dtype=float)
    error = np.asarray(predicted, dtype=float) - actual
    if not len(error) or np.isnan(error).any():
        raise ValueError("prévisions absentes ou incomplètes")
    total = np.abs(actual).sum()
    return {
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt((error**2).mean())),
        "wape": float(np.abs(error).sum() / total) if total else float("nan"),
        "bias": float(error.mean()),
    }


def value_added(model_error: float, reference_error: float) -> float:
    """Réduction relative de l'erreur par rapport à la référence (positive = mieux)."""
    return 1 - model_error / reference_error if reference_error else 0.0
