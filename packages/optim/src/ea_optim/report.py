"""Compte rendu lisible d'une proposition de planning."""

from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from .pipeline import Planning

_ROWS = [
    ("Heures supplémentaires (h)", "overtime_hours"),
    ("Coût des heures supplémentaires (USD)", "overtime_cost_usd"),
    ("Travail en attente cumulé (heures × jours)", "delayed_hour_days"),
    ("Travail restant à la fin (h)", "final_backlog_hours"),
    ("Compétences absentes (cas)", "missing_skill_days"),
    ("Jours dus non planifiés", "short_days"),
]


def _number(value: float) -> str:
    return f"{value:,.0f}".replace(",", " ")


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _comparison(planning: "Planning", prefix: str) -> str:
    usual = [getattr(r, f"{prefix}usual") for r in planning.teams]
    optimized = [getattr(r, f"{prefix}optimized") for r in planning.teams]
    rows = [
        [
            label,
            _number(sum(getattr(m, field) for m in usual)),
            _number(sum(getattr(m, field) for m in optimized)),
        ]
        for label, field in _ROWS
    ]
    return _table(["Indicateur", "Habitudes actuelles", "Proposition"], rows)


def render(tenant: str, synthetic: bool, planning: "Planning") -> str:
    first = planning.teams[0].team.dates
    forecast = planning.forecast
    parts = [
        f"# Proposition de planning — {tenant}",
        f"Du {first[0]:%d/%m/%Y} au {first[-1]:%d/%m/%Y}, avec les données connues au "
        f"{planning.origin:%d/%m/%Y}. **Proposition à valider par un responsable : rien n'est "
        "appliqué automatiquement.**",
    ]
    if synthetic:
        parts.append(
            "> **Données synthétiques.** Les gains ci-dessous ne sont pas ceux d'une entreprise "
            "réelle."
        )
    source = f"« {forecast.method} »" + ("" if forecast.retained else " (référence simple)")
    parts.append(
        f"Charge prévue par {source} ; erreur mesurée sur le test : "
        f"{100 * forecast.wape_test:.1f} %. « Habitudes actuelles » : repos habituel de chacun "
        "et heures supplémentaires décidées le jour même."
    )
    parts += ["## Sur la charge prévue", _comparison(planning, "")]
    if planning.teams[0].replay_usual is not None:
        parts += [
            "## Rejoué sur la charge réellement observée",
            "Les jours travaillés restent ceux de chaque planning ; les heures "
            "supplémentaires sont décidées le jour même dans les deux cas. C'est la mesure "
            "la plus honnête. Les absences y sont prises à leur taux habituel.",
            _comparison(planning, "replay_"),
        ]
    else:
        parts.append(
            "La période est à venir : le gain réel ne peut pas encore être mesuré. Utiliser "
            "`--origin` sur une date passée pour le rejouer."
        )

    rows = []
    for result in planning.teams:
        gap = result.solution.gap
        rows.append(
            [
                result.team.name,
                str(len(result.team.employees)),
                _number(result.usual.overtime_hours),
                _number(result.optimized.overtime_hours),
                result.solution.status,
                "—" if gap is None else f"{100 * gap:.0f} %",
            ]
        )
    parts += [
        "## Par équipe",
        _table(
            [
                "Équipe", "Effectif", "H. sup habituelles", "H. sup proposées", "Statut",
                "Écart max. à l'optimum",
            ],
            rows,
        ),
        "« Optimal » : prouvé le meilleur du modèle, aux coûts configurés. « Faisable » : valide, "
        "avec au plus l'écart indiqué. « Habituel » : le solveur n'a pas trouvé mieux que le "
        "planning actuel.",
        "## Ce qui limite la solution",
    ]  # fmt: skip
    limited = [f"- **{r.team.name}** : {' ; '.join(r.limits)}." for r in planning.teams if r.limits]
    parts.append(
        "\n".join(limited)
        if limited
        else "La charge prévue est couverte sans heures supplémentaires ni report."
    )

    daily = pd.concat(
        pd.DataFrame(
            {
                "date": r.team.dates,
                "charge": r.team.demand,
                "présents": r.solution.plan.works.sum(axis=0),
                "sup": r.solution.plan.overtime.sum(axis=0),
            }
        )
        for r in planning.teams
    )
    week = daily.groupby("date").sum().head(7)
    parts += [
        "## Première semaine, toutes équipes",
        _table(
            ["Jour", "Charge prévue (h)", "Personnes planifiées", "Heures sup"],
            [
                [f"{day:%d/%m}", _number(r["charge"]), _number(r["présents"]), _number(r["sup"])]
                for day, r in week.iterrows()
            ],
        ),
        "Le détail par personne est dans `schedule.csv`.",
    ]
    return "\n\n".join(parts) + "\n"
