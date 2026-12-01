"""Modèle final, fiche modèle et suivi MLflow local."""

import json
import os
from pathlib import Path

import joblib
import pandas as pd

from .config import LearningConfig
from .conformal import Calibration
from .evaluate import Evaluation
from .models import FittedModel


def aggregate_calibrations(
    evaluation: Evaluation, config: LearningConfig, method: str
) -> dict[str, Calibration]:
    """Marges calibrées sur les erreurs des totaux : entreprise entière et par site."""
    predictions = evaluation.predictions.assign(
        site=evaluation.predictions["series_id"].str.split("/").str[0]
    )
    limits = config.tasks[evaluation.task].horizon_buckets
    result = {}
    for name, keys in (("total", []), ("site", ["site"])):
        totals = predictions.groupby([*keys, "origin", "target", "horizon"], as_index=False)[
            ["y", method]
        ].sum()
        result[name] = Calibration(totals, method, config.intervals.coverage, limits, None)
    return result


def save_model(evaluation: Evaluation, config: LearningConfig, folder: Path, context: dict) -> Path:
    """Réentraîne la méthode retenue sur tout l'historique et écrit sa fiche."""
    dataset = evaluation.dataset
    served = evaluation.served
    candidate = next(c for c in dataset.baselines + dataset.candidates if c.name == served)
    model = FittedModel(candidate, dataset, config).fit(dataset.frame)
    calibration = Calibration(
        evaluation.predictions,
        served,
        config.intervals.coverage,
        config.tasks[evaluation.task].horizon_buckets,
        dataset.scale_column,
    )
    folder = folder / dataset.code
    folder.mkdir(parents=True, exist_ok=True)
    saved = {"model": model, "calibration": calibration}
    if evaluation.task == "sales":
        # L'incertitude d'un total n'est pas la somme de celles des séries.
        saved["aggregates"] = aggregate_calibrations(evaluation, config, served)
    joblib.dump(saved, folder / "model.joblib")

    card = context | {
        "code": dataset.code,
        "label": dataset.label,
        "unit": dataset.unit,
        "method": served,
        "model_beats_reference_on_validation": evaluation.retained,
        "confirmed_on_test": evaluation.confirmed,
        "reference": evaluation.reference,
        "candidate": evaluation.selected,
        "features": dataset.features,
        "training_rows": len(dataset.frame),
        "training_period": [
            str(dataset.frame["origin"].min().date()),
            str(dataset.frame["target"].max().date()),
        ],
        "folds": [
            {"split": f.split, "from": str(f.cutoff.date()), "to": str(f.end.date())}
            for f in evaluation.folds
        ],
        "metrics": evaluation.metrics.to_dict("records"),
        "by_horizon": evaluation.by_horizon.to_dict("records"),
        "interval_coverage": evaluation.coverage.to_dict("records"),
        "seed": config.seed,
    }
    text = json.dumps(card, ensure_ascii=False, indent=2) + "\n"
    (folder / "model_card.json").write_text(text, encoding="utf-8", newline="\n")
    return folder


def track(evaluation: Evaluation, config: LearningConfig, folder: Path, store: Path,
          context: dict) -> str:  # fmt: skip
    """Enregistre l'essai dans une base MLflow locale ; rien n'est envoyé à l'extérieur."""
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    os.environ["DO_NOT_TRACK"] = "true"
    import mlflow

    store = store.resolve()
    store.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(store / 'mlflow.db').as_posix()}")
    name = f"{context['tenant_id']}-{evaluation.dataset.code}"
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=(store / "artifacts" / name).as_uri())
    mlflow.set_experiment(name)

    with mlflow.start_run(run_name=evaluation.served) as run:
        mlflow.set_tags({k: str(v) for k, v in context.items()})
        mlflow.log_params(
            {
                "method": evaluation.served,
                "reference": evaluation.reference,
                "seed": config.seed,
                "folds": config.backtest.folds,
                "fold_days": config.backtest.fold_days,
            }
        )
        slugs = {m: f"m{i}" for i, m in enumerate(pd.unique(evaluation.metrics["method"]))}
        mlflow.log_dict({v: k for k, v in slugs.items()}, "methods.json")
        for row in evaluation.metrics.itertuples():
            for metric in ("mae", "rmse", "wape", "bias"):
                key = f"{row.split}_{metric}_{slugs[row.method]}"
                mlflow.log_metric(key, getattr(row, metric))
        for split in ("validation", "test"):
            mlflow.log_metric(f"{split}_wape", evaluation.metric(evaluation.served, split))
        mlflow.log_metric("retained", float(evaluation.retained))
        mlflow.log_metric("confirmed", float(evaluation.confirmed))
        mlflow.log_artifacts(str(folder))
        return run.info.run_id
