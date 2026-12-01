"""Choix du modèle sur la validation, puis mesure sur le test."""

from dataclasses import dataclass

import pandas as pd

from .backtest import Fold, run
from .config import LearningConfig
from .conformal import Calibration, bucket
from .dataset import Dataset
from .metrics import scores, value_added


@dataclass(frozen=True)
class Evaluation:
    task: str
    dataset: Dataset
    folds: list[Fold]
    predictions: pd.DataFrame
    metrics: pd.DataFrame  # méthode × période
    by_horizon: pd.DataFrame  # test, par groupe d'horizons
    coverage: pd.DataFrame  # test, par niveau et groupe d'horizons
    reference: str  # meilleure référence sur la validation
    selected: str  # meilleur candidat sur la validation
    retained: bool  # bat la référence sur la validation
    confirmed: bool  # et encore sur le test

    @property
    def served(self) -> str:
        """La méthode à utiliser : le candidat s'il est retenu, sinon la référence."""
        return self.selected if self.retained else self.reference

    def metric(self, method: str, split: str, name: str = "wape") -> float:
        rows = self.metrics.query("method == @method and split == @split")
        return float(rows[name].iloc[0])


def _metrics(predictions: pd.DataFrame, dataset: Dataset) -> pd.DataFrame:
    rows = []
    for split, part in predictions.groupby("split"):
        for kind, methods in (("référence", dataset.baselines), ("candidat", dataset.candidates)):
            for method in methods:
                measured = scores(part["y"], part[method.name])
                rows.append({"method": method.name, "kind": kind, "split": split} | measured)
    return pd.DataFrame(rows)


def _coverage(
    predictions: pd.DataFrame, dataset: Dataset, method: str, config: LearningConfig,
    folds: list[Fold], limits: list[int],
) -> pd.DataFrame:  # fmt: skip
    """Pour chaque fenêtre de test, calibre sur les erreurs déjà observables."""
    rows = []
    for fold in folds:
        if fold.split != "test":
            continue
        history = predictions[
            (predictions["fold"] < fold.number) & (predictions["target"] <= fold.cutoff)
        ]
        current = predictions[predictions["fold"] == fold.number]
        calibration = Calibration(
            history, method, config.intervals.coverage, limits, dataset.scale_column
        )
        for level in config.intervals.coverage:
            low, high = calibration.interval(
                current, current[method].to_numpy(), level, dataset.non_negative
            )
            actual = current["y"].to_numpy()
            rows.append(
                pd.DataFrame(
                    {
                        "level": level,
                        "bucket": bucket(current["horizon"].to_numpy(), limits),
                        "covered": (actual >= low) & (actual <= high),
                        "width": high - low,
                    }
                )
            )
    detail = pd.concat(rows, ignore_index=True)
    summary = detail.groupby(["level", "bucket"], as_index=False).agg(
        coverage=("covered", "mean"), mean_width=("width", "mean"), rows=("covered", "size")
    )
    summary["horizon_max"] = [limits[k] for k in summary.pop("bucket")]
    return summary


def evaluate(task: str, dataset: Dataset, config: LearningConfig) -> Evaluation:
    predictions, folds = run(dataset, config)
    metrics = _metrics(predictions, dataset)
    validation = metrics[metrics["split"] == "validation"].set_index("method")
    reference = validation.loc[[b.name for b in dataset.baselines], "wape"].idxmin()
    selected = validation.loc[[c.name for c in dataset.candidates], "wape"].idxmin()
    retained = bool(validation.at[selected, "wape"] < validation.at[reference, "wape"])
    served = selected if retained else reference

    limits = config.tasks[task].horizon_buckets
    test = predictions[predictions["split"] == "test"]
    groups = bucket(test["horizon"].to_numpy(), limits)
    by_horizon = []
    for k, part in test.groupby(groups):
        model = scores(part["y"], part[selected])
        base = scores(part["y"], part[reference])
        by_horizon.append(
            {
                "horizon_max": limits[k],
                "wape_model": model["wape"],
                "wape_reference": base["wape"],
                "mae_model": model["mae"],
                "mae_reference": base["mae"],
                "value_added": value_added(model["mae"], base["mae"]),
            }
        )
    overall = metrics[metrics["split"] == "test"].set_index("method")
    confirmed = retained and bool(overall.at[selected, "wape"] < overall.at[reference, "wape"])
    return Evaluation(
        task=task,
        dataset=dataset,
        folds=folds,
        predictions=predictions,
        metrics=metrics,
        by_horizon=pd.DataFrame(by_horizon),
        coverage=_coverage(predictions, dataset, served, config, folds, limits),
        reference=reference,
        selected=selected,
        retained=retained,
        confirmed=confirmed,
    )
