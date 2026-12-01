"""Ligne de commande : `ea-learn train` et `ea-learn detect`."""

import argparse
import json
import sys
import time
from pathlib import Path

from ea_canonical.zones import DataLake

from .anomaly.config import load_config as load_anomaly_config
from .anomaly.pipeline import detect_tenant
from .config import LearningConfig, load_config
from .evaluate import Evaluation, evaluate
from .registry import save_model, track
from .report import render, verdict
from .source import load_source
from .tasks import BUILDERS


def train(
    data_dir: str | Path,
    config: LearningConfig,
    tasks: list[str],
    models_dir: str | Path,
    report_file: str | Path,
    mlflow_dir: str | Path | None,
) -> list[Evaluation]:
    data_dir = Path(data_dir).resolve()
    lake = DataLake(data_dir.parent, data_dir.name)
    metadata_file = data_dir / "metadata.json"
    # Sans preuve du contraire, des données sans métadonnées sont traitées comme réelles.
    metadata = (
        json.loads(metadata_file.read_text(encoding="utf-8")) if metadata_file.exists() else {}
    )
    context = {"tenant_id": lake.tenant_id, "synthetic": bool(metadata.get("synthetic", False))}
    source = load_source(lake)

    evaluations = []
    for task in tasks:
        start = time.perf_counter()
        evaluation = evaluate(task, BUILDERS[task](source, config), config)
        folder = save_model(evaluation, config, Path(models_dir) / lake.tenant_id, context)
        if mlflow_dir is not None:
            track(evaluation, config, folder, Path(mlflow_dir), context)
        print(f"{evaluation.dataset.code} ({time.perf_counter() - start:.0f} s) : "
              f"{verdict(evaluation).replace('**', '')}", flush=True)  # fmt: skip
        evaluations.append(evaluation)

    report = Path(report_file)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(render(evaluations, context), encoding="utf-8", newline="\n")
    return evaluations


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ea-learn", description="EA-Learning")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("train", help="entraîne et évalue les modèles")
    command.add_argument("--data", required=True, help="dossier d'un tenant (zone canonical)")
    command.add_argument("--config", default="configs/learning.yaml")
    command.add_argument("--task", choices=[*BUILDERS, "all"], default="all")
    command.add_argument("--models", default="data/models", help="dossier des modèles")
    command.add_argument("--report", help="compte rendu Markdown")
    command.add_argument("--mlflow", default="data/mlflow", help="dossier de suivi MLflow")
    command.add_argument("--no-mlflow", action="store_true")

    detect = commands.add_parser("detect", help="détecte les anomalies")
    detect.add_argument("--data", required=True, help="dossier d'un tenant (zone canonical)")
    detect.add_argument("--config", default="configs/anomaly.yaml")
    detect.add_argument("--out", default="data/alerts", help="dossier des alertes")
    detect.add_argument("--report", help="compte rendu Markdown")
    detect.add_argument(
        "--evaluate",
        action="store_true",
        help="note les alertes avec la vérité terrain du simulateur",
    )
    return parser


def _detect(args: argparse.Namespace) -> int:
    report = args.report or f"reports/anomalies_{Path(args.data).name}.md"
    try:
        detection = detect_tenant(
            args.data, load_anomaly_config(args.config), args.out, report, args.evaluate
        )
    except (OSError, ValueError) as error:
        print(f"Erreur : {error}", file=sys.stderr)
        return 1
    print(f"{len(detection.alerts)} alertes. Compte rendu : {report}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "detect":
        return _detect(args)
    tasks = list(BUILDERS) if args.task == "all" else [args.task]
    report = args.report or f"reports/learning_{Path(args.data).name}.md"
    try:
        train(
            args.data,
            load_config(args.config),
            tasks,
            args.models,
            report,
            None if args.no_mlflow else args.mlflow,
        )
    except (OSError, ValueError) as error:
        print(f"Erreur : {error}", file=sys.stderr)
        return 1
    print(f"Compte rendu : {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
