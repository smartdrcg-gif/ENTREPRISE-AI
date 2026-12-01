"""Ligne de commande : `ea-optim plan`."""

import argparse
import sys
from pathlib import Path

from ea_learning.config import load_config as load_learning_config

from .config import load_config
from .pipeline import plan_tenant


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ea-optim", description="EA-Optim")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("plan", help="propose un planning du personnel")
    command.add_argument("--data", required=True, help="dossier d'un tenant (zone canonical)")
    command.add_argument("--config", default="configs/planning.yaml")
    command.add_argument("--learning-config", default="configs/learning.yaml")
    command.add_argument("--origin", help="date (AAAA-MM-JJ) à partir de laquelle planifier")
    command.add_argument("--leave", help="CSV des congés approuvés : employee_id,date")
    command.add_argument("--out", default="data/plans", help="dossier des plannings")
    command.add_argument("--report", help="compte rendu Markdown")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    report = args.report or f"reports/planning_{Path(args.data).name}.md"
    try:
        planning = plan_tenant(
            args.data,
            load_config(args.config),
            load_learning_config(args.learning_config),
            args.out,
            report,
            args.origin,
            args.leave,
        )
    except (OSError, ValueError) as error:
        print(f"Erreur : {error}", file=sys.stderr)
        return 1
    usual = sum(r.usual.overtime_hours for r in planning.teams)
    proposed = sum(r.optimized.overtime_hours for r in planning.teams)
    print(
        f"Heures supplémentaires prévues : {usual:.0f} h (habitudes) → {proposed:.0f} h "
        f"(proposition). Compte rendu : {report}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
