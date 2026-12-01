"""Modèles tabulaires derrière une même interface : fit(frame, y) et predict(frame)."""

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import LearningConfig
from .dataset import Candidate, Dataset


class FittedModel:
    """Applique si besoin l'écart à une colonne de référence."""

    def __init__(self, candidate: Candidate, dataset: Dataset, config: LearningConfig) -> None:
        self.candidate = candidate
        self.features = dataset.features
        self.categorical = dataset.categorical
        self.non_negative = dataset.non_negative
        self.config = config
        self.estimator: Any = None

    def fit(self, frame: pd.DataFrame) -> "FittedModel":
        candidate = self.candidate
        if candidate.column:
            return self
        y = frame["y"].to_numpy(dtype=float)
        if candidate.offset:
            y = y - frame[candidate.offset].to_numpy(dtype=float)
        params = self.config.models[candidate.params]
        if candidate.model == "ridge":
            self.estimator = self._ridge(params).fit(frame[self.features], y)
        elif candidate.model == "lightgbm":
            estimator = lgb.LGBMRegressor(
                **params,
                objective=candidate.objective,
                subsample_freq=1,
                random_state=self.config.seed,
                deterministic=True,
                force_row_wise=True,
                verbosity=-1,
            )
            categorical = [c for c in self.categorical if c in self.features]
            self.estimator = estimator.fit(
                frame[self.features], y, categorical_feature=categorical or "auto"
            )
        else:
            raise ValueError(f"modèle inconnu : {candidate.model}")
        return self

    @staticmethod
    def _ridge(params: dict) -> Pipeline:
        return make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            Ridge(**params),
        )

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        candidate = self.candidate
        if candidate.column:
            return frame[candidate.column].to_numpy(dtype=float)
        result = np.asarray(self.estimator.predict(frame[self.features]), dtype=float)
        if candidate.offset:
            result = result + frame[candidate.offset].to_numpy(dtype=float)
        return np.clip(result, 0, None) if self.non_negative else result
