"""Ligne de commande : `ea-api serve`."""

import argparse
import os
import secrets
import sys

import uvicorn

from .api import create_app
from .factory import open_service


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ea-api", description="API EA-Predict")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="démarre l'API en local")
    serve.add_argument("--data", required=True, help="dossier d'un tenant")
    serve.add_argument("--role", default="direction", help="rôle associé au jeton")
    serve.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    token = os.environ.get("EA_API_TOKEN")
    try:
        if not token:
            token = secrets.token_urlsafe(32)
            print(f"Jeton temporaire (valable jusqu'à l'arrêt) : {token}")
        service = open_service(args.data)
        ui = service.paths.root / "packages" / "workspace" / "dist"
        built = (ui / "index.html").is_file()
        app = create_app(service, {token: args.role}, ui if built else None)
    except (OSError, ValueError) as error:
        print(f"Erreur : {error}", file=sys.stderr)
        return 1
    if built:
        print(f"Interface : http://127.0.0.1:{args.port}/")
    else:
        print("Interface non construite : npm --prefix packages/workspace run build")
    print(f"Documentation : http://127.0.0.1:{args.port}/docs")
    # Écoute locale uniquement : l'exposition réseau demandera TLS et une vraie identité.
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
