"""Ligne de commande : `ea-assistant demo | ask | chat | mcp`."""

import argparse
import json
import sys

from ea_predict.factory import open_gateway, open_service

from .assistant import Answer, Assistant
from .demo import run_demo
from .llm import LLMError, create_provider
from .mcp_server import serve_stdio


def _parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", required=True, help="dossier d'un tenant")
    common.add_argument("--root", default=".", help="dossier de l'installation")
    common.add_argument("--role", default="direction")

    model = argparse.ArgumentParser(add_help=False)
    model.add_argument("--provider", choices=["ollama", "anthropic"], default="ollama")
    model.add_argument("--model", help="nom du modèle")
    model.add_argument(
        "--allow-external",
        action="store_true",
        help="autorise l'envoi de résultats agrégés à un service externe",
    )

    parser = argparse.ArgumentParser(prog="ea-assistant", description="EA-Intelligence")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", parents=[common], help="scénario de bout en bout, sans modèle")
    ask = commands.add_parser("ask", parents=[common, model], help="pose une question")
    ask.add_argument("question")
    commands.add_parser("chat", parents=[common, model], help="conversation question par question")
    commands.add_parser("mcp", parents=[common], help="serveur MCP (entrée/sortie standard)")
    return parser


def _confirm(name: str, arguments: dict) -> bool:
    print(
        f"\nL'assistant demande à exécuter « {name} » : {json.dumps(arguments, ensure_ascii=False)}"
    )
    try:
        return input("Confirmer ? [o/N] ").strip().lower() in ("o", "oui")
    except EOFError:
        return False


def format_answer(answer: Answer) -> str:
    lines = [answer.text, ""]
    if not answer.calls:
        lines.append("ATTENTION : aucun outil n'a été appelé ; la réponse n'est pas fondée.")
    else:
        lines.append("Outils appelés :")
        for call in answer.calls:
            status = f"erreur : {call.error}" if call.error else "ok"
            lines.append(
                f"  - {call.name} {json.dumps(call.arguments, ensure_ascii=False)} → {status}"
            )
    if answer.unverified:
        lines.append(
            "ATTENTION : chiffres introuvables dans les résultats, à ne pas utiliser : "
            + ", ".join(answer.unverified)
        )
    if not answer.complete:
        lines.append("ATTENTION : réponse interrompue, trop d'appels d'outils.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if args.command != "mcp" and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        channel = "mcp" if args.command == "mcp" else "assistant"
        gateway = open_gateway(open_service(args.data, args.root), args.role, channel)
        if args.command == "mcp":
            serve_stdio(gateway)
            return 0
        if args.command == "demo":
            print(run_demo(gateway))
            return 0
        provider = create_provider(args.provider, args.model)
        if provider.external and not args.allow_external:
            print(
                f"Erreur : {provider.name} est un service externe. Les résultats agrégés des "
                "outils lui seraient envoyés ; ajouter --allow-external pour l'accepter.",
                file=sys.stderr,
            )
            return 1
        assistant = Assistant(gateway, provider, _confirm)
        if args.command == "ask":
            print(format_answer(assistant.ask(args.question)))
            return 0
        print(f"Assistant ({provider.name}). Ligne vide pour quitter. Chaque question est "
              "traitée séparément.")  # fmt: skip
        while True:
            try:
                question = input("\n> ").strip()
            except EOFError:
                return 0
            if not question:
                return 0
            print(format_answer(assistant.ask(question)))
    except (OSError, ValueError, PermissionError, LLMError) as error:
        print(f"Erreur : {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
