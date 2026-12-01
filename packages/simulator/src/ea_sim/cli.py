"""Ligne de commande : `ea-sim generate` et `ea-sim report`."""

import argparse
import sys
import time

from pydantic import ValidationError

from .config import SimulationConfig, load_config
from .engine import simulate
from .export import export
from .report import write_report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ea-sim", description="Simulateur d'entreprise causal")
    commands = parser.add_subparsers(dest="command", required=True)

    generate = commands.add_parser("generate", help="génère un jeu de données synthétiques")
    generate.add_argument("--config", required=True, help="fichier YAML du profil")
    generate.add_argument("--out", default="data/synthetic", help="dossier de sortie")
    generate.add_argument("--seed", type=int, help="remplace la graine du fichier")
    generate.add_argument("--csv", action="store_true", help="écrit aussi des fichiers CSV")

    report = commands.add_parser("report", help="produit le rapport de contrôle visuel")
    report.add_argument("--data", required=True, help="dossier d'un jeu généré")
    report.add_argument("--out", default="reports/sim_check.html", help="fichier HTML produit")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "report":
            path = write_report(args.data, args.out)
            print(f"Rapport écrit : {path}")
            return 0
        config = load_config(args.config)
        if args.seed is not None:
            config = SimulationConfig.model_validate(config.model_dump() | {"seed": args.seed})
        start = time.perf_counter()
        target = export(simulate(config), args.out, csv=args.csv)
        elapsed = time.perf_counter() - start
        print(f"Données synthétiques écrites dans {target} en {elapsed:.1f} s")
        return 0
    except (OSError, ValueError, ValidationError) as error:
        print(f"Erreur : {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
