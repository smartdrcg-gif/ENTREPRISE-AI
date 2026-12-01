"""Outils temporels sur des matrices jours × séries.

Convention : une variable calculée à l'origine t n'utilise que les lignes <= t.
"""

import numpy as np
import pandas as pd


def daily_matrix(
    frame: pd.DataFrame, days: pd.DatetimeIndex, keys: list[str], value: str, series: pd.Index
) -> np.ndarray:
    """Somme de `value` par jour et par série ; zéro quand rien n'est observé."""
    table = frame.pivot_table(index="date", columns=keys, values=value, aggfunc="sum")
    return table.reindex(index=days, columns=series).fillna(0).to_numpy(dtype=float)


def rolling_mean(matrix: np.ndarray, window: int) -> np.ndarray:
    """Moyenne des `window` jours se terminant à t ; NaN tant que la fenêtre est incomplète."""
    total = np.cumsum(matrix, axis=0)
    total[window:] = total[window:] - total[:-window]
    result = total / window
    result[: window - 1] = np.nan
    return result


def rolling_std(matrix: np.ndarray, window: int) -> np.ndarray:
    variance = rolling_mean(matrix**2, window) - rolling_mean(matrix, window) ** 2
    return np.sqrt(np.clip(variance, 0, None))


def take(matrix: np.ndarray, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """matrix[rows, columns], avec NaN pour les jours antérieurs au début des données."""
    result = np.full(len(rows), np.nan)
    known = rows >= 0
    result[known] = matrix[rows[known], columns[known]]
    return result


def same_weekday(
    matrix: np.ndarray, origins: np.ndarray, horizons: np.ndarray, columns: np.ndarray, weeks: int
) -> tuple[np.ndarray, np.ndarray]:
    """Dernière valeur et moyenne des `weeks` dernières valeurs du jour de semaine visé."""
    last = origins + horizons - 7 * np.ceil(horizons / 7).astype(int)
    values = np.stack([take(matrix, last - 7 * k, columns) for k in range(weeks)])
    counts = np.sum(~np.isnan(values), axis=0)
    total = np.nansum(values, axis=0)
    mean = np.where(counts > 0, total / np.maximum(counts, 1), np.nan)
    return values[0], mean


def calendar_features(
    days: pd.DatetimeIndex, holidays: list[tuple[int, int]], prefix: str = "target"
) -> dict[str, np.ndarray]:
    """Le calendrier est connu à l'avance : il peut porter sur la date visée."""
    off = set(holidays)
    return {
        f"{prefix}_weekday": days.day_of_week.to_numpy(),
        f"{prefix}_month": days.month.to_numpy(),
        f"{prefix}_day": days.day.to_numpy(),
        f"{prefix}_day_of_year": days.day_of_year.to_numpy(),
        f"{prefix}_is_holiday": np.array([(d.month, d.day) in off for d in days], dtype=int),
        f"{prefix}_is_month_end": np.asarray(days.is_month_end, dtype=int),
    }


def grid(
    n_days: int, n_series: int, horizons: list[int], stride: int, first_origin: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Toutes les combinaisons origine × série × horizon dont la cible est observée."""
    origins = np.arange(first_origin, n_days - 1, stride)
    o, s, h = np.meshgrid(origins, np.arange(n_series), np.asarray(horizons), indexing="ij")
    o, s, h = o.ravel(), s.ravel(), h.ravel()
    observed = o + h < n_days
    return o[observed], s[observed], h[observed]
