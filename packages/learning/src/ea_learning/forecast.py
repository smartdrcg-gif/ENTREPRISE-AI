"""Prévisions au-delà des données connues, avec la méthode retenue au backtest."""

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd

from .config import LearningConfig
from .evaluate import evaluate
from .models import FittedModel
from .source import Source
from .tasks import BUILDERS, workload


@dataclass(frozen=True)
class WorkloadForecast:
    frame: pd.DataFrame  # date, site_id, department_id, hours
    method: str
    retained: bool  # faux : la référence simple est utilisée
    wape_test: float


def forecast_workload(source: Source, config: LearningConfig, days: int) -> WorkloadForecast:
    """Charge nouvelle des `days` jours suivant la fin de `source`.

    La méthode est choisie par le même backtest qu'à l'entraînement, sur les seules
    données fournies.
    """
    history = workload.build(source, config)
    evaluation = evaluate("workload", history, config)
    candidate = next(
        c for c in history.baselines + history.candidates if c.name == evaluation.served
    )
    model = FittedModel(candidate, history, config).fit(history.frame)

    ahead = workload.build(source, config, future_days=days).frame
    parts = ahead["series_id"].str.split("/", expand=True)
    frame = pd.DataFrame(
        {
            "date": ahead["target"],
            "site_id": parts[0],
            "department_id": parts[1],
            "hours": model.predict(ahead).clip(min=0),
        }
    )
    return WorkloadForecast(
        frame=frame.sort_values(["date", "site_id", "department_id"], ignore_index=True),
        method=evaluation.served,
        retained=evaluation.retained,
        wape_test=evaluation.metric(evaluation.served, "test"),
    )


CODES = {"sales": "AI-COM-001", "workload": "AI-RH-001", "cash": "AI-FIN-001"}


@dataclass(frozen=True)
class SavedModel:
    card: dict
    content: dict


def load_saved(models_dir: Path, tenant_id: str, task: str) -> SavedModel:
    """Charge un modèle entraîné par cette installation.

    La lecture d'un fichier joblib peut exécuter du code : `models_dir` ne doit
    contenir que des modèles produits localement par `ea-learn train`.
    """
    folder = Path(models_dir) / tenant_id / CODES[task]
    if not (folder / "model.joblib").exists():
        raise FileNotFoundError(
            f"modèle {CODES[task]} absent pour {tenant_id} : lancer « ea-learn train »"
        )
    card = json.loads((folder / "model_card.json").read_text(encoding="utf-8"))
    if card["tenant_id"] != tenant_id:
        raise ValueError("le modèle appartient à un autre tenant")
    return SavedModel(card, joblib.load(folder / "model.joblib"))


def predict_ahead(
    source: Source, config: LearningConfig, task: str, saved: SavedModel, days: int
) -> pd.DataFrame:
    """Prévisions des `days` jours suivant les données, par série et par horizon."""
    if task == "cash":
        horizons = sorted({h for h in config.tasks["cash"].horizons if h <= days} | {days})
        dataset = BUILDERS[task](source, config, ahead=horizons)
    else:
        dataset = BUILDERS[task](source, config, future_days=days)
    frame = dataset.frame
    return frame.assign(forecast=saved.content["model"].predict(frame))
