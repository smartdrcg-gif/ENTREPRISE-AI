"""Deux façons de décider qu'un signal est anormal.

- seuils statistiques : la référence simple ;
- Isolation Forest : réappris chaque mois sur le seul passé.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .config import AnomalyConfig

METHODS = ("statistical", "isolation_forest")
# Nombre maximal de scores passés utilisés pour fixer le seuil.
THRESHOLD_SAMPLE = 20_000


def statistical(signals: pd.DataFrame, family: str, config: AnomalyConfig) -> pd.DataFrame:
    threshold = config.families[family].threshold
    scored = signals.assign(method="statistical", level=signals["score"].astype(float) / threshold)
    return scored.assign(flagged=scored["level"] >= 1)


def isolation_forest(signals: pd.DataFrame, family: str, config: AnomalyConfig) -> pd.DataFrame:
    """`level` = score d'isolement rapporté au seuil observé dans le passé."""
    settings = config.isolation_forest
    level = np.zeros(len(signals))
    flagged = np.zeros(len(signals), dtype=bool)
    features = [c for c in signals.columns if c.startswith("x_")]
    if features:
        values = np.nan_to_num(signals[features].to_numpy(dtype=float))
        months = signals["date"].dt.to_period("M")
        adverse = signals["score"].to_numpy(dtype=float) > 0
        sampler = np.random.default_rng(config.seed)
        for month in months.unique():
            current = np.flatnonzero(months == month)
            past = np.flatnonzero(signals["date"] < month.start_time)
            if len(past) < settings.min_training_rows:
                continue
            forest = IsolationForest(n_estimators=settings.trees, random_state=config.seed)
            forest.fit(values[past])
            if len(past) > THRESHOLD_SAMPLE:
                past = sampler.choice(past, THRESHOLD_SAMPLE, replace=False)
            threshold = np.quantile(-forest.score_samples(values[past]), settings.alert_quantile)
            level[current] = -forest.score_samples(values[current]) / threshold
            # Un écart favorable (ventes record, aucune absence) n'est pas une alerte.
            flagged[current] = (level[current] >= 1) & adverse[current]
    return signals.assign(method="isolation_forest", level=level, flagged=flagged)


def forest_coverage(signals: pd.DataFrame, config: AnomalyConfig) -> float:
    """Part de la période surveillée où la forêt disposait d'assez d'historique."""
    watched = signals.loc[signals["date"] >= signals.attrs["first_alert"], "date"]
    if watched.empty:
        return 0.0
    # Un mois est noté si les mois précédents fournissent le minimum de lignes.
    starts = watched.dt.to_period("M").dt.start_time
    past = np.searchsorted(np.sort(signals["date"].to_numpy()), starts.to_numpy(), side="left")
    return float(np.mean(past >= config.isolation_forest.min_training_rows))


def detect(signals: pd.DataFrame, family: str, method: str, config: AnomalyConfig) -> pd.DataFrame:
    run = {"statistical": statistical, "isolation_forest": isolation_forest}[method]
    scored = run(signals, family, config)
    first_alert = signals.attrs["first_alert"]
    return scored[scored["flagged"] & (scored["date"] >= first_alert)]
