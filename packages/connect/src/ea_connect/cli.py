"""Ligne de commande : `ea-connect discover | suggest | approve | import`."""

import argparse
import os
import sys
from pathlib import Path

import sqlalchemy as sa
from ea_canonical.validation import CanonicalValidationError
from ea_canonical.zones import DataLake

from .base import BaseConnector, ConnectorError
from .connectors import FileConnector, SqlConnector, laravel_connector
from .ingest import ingest
from .mapping import approve, load_mapping, save_mapping
from .report import analysis, import_summary
from .suggest import suggest_mapping


def _parser() -> argparse.ArgumentParser:
    source = argparse.ArgumentParser(add_help=False)
    origin = source.add_mutually_exclusive_group(required=True)
    origin.add_argument("--files", help="dossier de fichiers CSV, Excel ou Parquet")
    origin.add_argument("--laravel-env", help="fichier .env d'une application Laravel")
    origin.add_argument(
        "--url", help="adresse SQL sans mot de passe ; celui-ci est lu dans EA_SOURCE_PASSWORD"
    )
    source.add_argument("--source", required=True, help="nom de la source, par exemple erp")

    parser = argparse.ArgumentParser(prog="ea-connect", description="EA-Connect (lecture seule)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("discover", parents=[source], help="liste les tables ou fichiers")
    suggest = commands.add_parser("suggest", parents=[source], help="propose un mapping")
    suggest.add_argument("--mappings", default="data/mappings")
    suggest.add_argument("--report", help="compte rendu Markdown")
    accept = commands.add_parser("approve", help="approuve un mapping relu")
    accept.add_argument("mapping")
    accept.add_argument("--by", required=True, help="nom de la personne qui approuve")
    accept.add_argument("--mappings", default="data/mappings")
    load = commands.add_parser("import", parents=[source], help="importe vers le canonique")
    load.add_argument("--mapping", required=True)
    load.add_argument("--tenant", required=True)
    load.add_argument("--out", default="data/tenants")
    load.add_argument("--replace", action="store_true", help="remplace la zone canonique")
    return parser


def _connector(args: argparse.Namespace) -> BaseConnector:
    if args.files:
        return FileConnector(args.files, args.source)
    if args.laravel_env:
        return laravel_connector(args.laravel_env, args.source)
    url = sa.make_url(args.url)
    if url.password:
        raise ValueError("ne pas écrire le mot de passe dans la commande : EA_SOURCE_PASSWORD")
    if os.environ.get("EA_SOURCE_PASSWORD"):
        url = url.set(password=os.environ["EA_SOURCE_PASSWORD"])
    return SqlConnector(url, args.source)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        if args.command == "approve":
            print(f"Mapping approuvé : {approve(args.mapping, args.by, args.mappings)}")
            return 0
        with _connector(args) as connector:
            if args.command == "discover":
                for item in connector.discover():
                    rows = "?" if item.rows is None else item.rows
                    print(f"{item.name}  ({item.kind}, {rows} lignes)")
            elif args.command == "suggest":
                mapping = suggest_mapping(connector)
                path = save_mapping(mapping, args.mappings)
                report = Path(args.report or f"reports/connect_{args.source}.md")
                report.parent.mkdir(parents=True, exist_ok=True)
                report.write_text(analysis(connector, mapping, path.as_posix()), encoding="utf-8")
                print(f"{len(mapping.entities)} entités proposées. À relire : {path}")
                print(f"Compte rendu : {report}")
            else:
                lake = DataLake(args.out, args.tenant)
                reports = ingest(connector, load_mapping(args.mapping), lake, args.replace)
                print(import_summary(reports))
                print(f"Données canoniques : {lake.canonical}")
    except (OSError, ValueError, ConnectorError, CanonicalValidationError) as error:
        print(f"Erreur : {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
