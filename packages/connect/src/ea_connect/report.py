"""Compte rendu de l'analyse d'une source et de la proposition de mapping."""

from .base import BaseConnector
from .ingest import EntityReport
from .mapping import Mapping


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def analysis(connector: BaseConnector, mapping: Mapping, path: str) -> str:
    objects = connector.discover()
    used = {e.object for e in mapping.entities.values()}
    rows = [
        [
            entity,
            spec.object,
            f"{100 * (spec.confidence or 0):.0f} %",
            ", ".join(f"{f} ← {m.source}" for f, m in spec.columns.items()),
            ", ".join(spec.missing_required) or "—",
        ]
        for entity, spec in mapping.entities.items()
    ]
    unused = [[o.name, "?" if o.rows is None else str(o.rows)] for o in objects
              if o.name not in used]  # fmt: skip
    total = sum(o.rows or 0 for o in objects)
    return "\n\n".join(
        [
            f"# Analyse de la source « {mapping.source_system} »",
            f"{len(objects)} objets, {total} lignes au total. Seule la structure a été lue "
            "(noms, types, clés, nombre de lignes) ; aucune valeur.",
            "## Proposition de mapping (à relire)",
            "La confiance mesure la ressemblance des noms et des types. Elle ne garantit pas "
            "le sens des colonnes : chaque ligne doit être vérifiée.",
            _table(
                ["Entité canonique", "Objet source", "Confiance", "Champs proposés",
                 "Obligatoires manquants"],
                rows,
            )
            if rows
            else "Aucune correspondance suffisante.",
            f"Proposition enregistrée dans `{path}`.",
            "## Objets sans correspondance",
            _table(["Objet", "Lignes"], unused) if unused else "Aucun.",
        ]
    ) + "\n"  # fmt: skip


def import_summary(reports: list[EntityReport]) -> str:
    lines = []
    for report in reports:
        lines.append(
            f"{report.entity} ({report.object}) : {report.read} lues, {report.published} "
            f"publiées, {report.quarantined} en quarantaine, {report.excluded} filtrées"
        )
        lines += [f"    {count} × {reason}" for reason, count in report.reasons.items()]
    return "\n".join(lines)
