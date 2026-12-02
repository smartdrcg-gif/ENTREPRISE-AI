"""Développement local : démarre l'API et l'interface avec le jeton du fichier .env.

Le fichier .env est ignoré par git. Sans jeton, `ea-api` en crée un temporaire.
"""

import os
import sys
from pathlib import Path

from ea_connect.connectors.sql import read_env
from ea_predict.cli import main

ROOT = Path(__file__).resolve().parents[2]

if __name__ == "__main__":
    os.chdir(ROOT)
    env = ROOT / ".env"
    if env.is_file() and (token := read_env(env).get("EA_API_TOKEN")):
        os.environ.setdefault("EA_API_TOKEN", token)
    arguments = sys.argv[1:] or ["--data", "data/synthetic/SIM-0001", "--port", "8765"]
    sys.exit(main(["serve", *arguments]))
