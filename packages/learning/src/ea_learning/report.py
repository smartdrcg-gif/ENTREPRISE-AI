"""Compte rendu lisible des évaluations (Markdown)."""

from .evaluate import Evaluation

SYNTHETIC_WARNING = (
    "> **Données synthétiques.** Ces mesures montrent que la chaîne fonctionne sur un "
    "simulateur. Elles ne disent rien de la performance chez un client réel."
)


def _number(value: float) -> str:
    if abs(value) >= 1000:
        return f"{value:,.0f}".replace(",", " ")
    return f"{value:.2f}".replace(".", ",")


def _percent(value: float) -> str:
    return f"{100 * value:.1f}".replace(".", ",") + " %"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def verdict(evaluation: Evaluation) -> str:
    if not evaluation.retained:
        return (
            f"**Modèle non retenu** : aucun candidat ne bat « {evaluation.reference} » sur la "
            "validation. La référence reste en service."
        )
    if not evaluation.confirmed:
        return (
            f"**Retenu sur la validation mais non confirmé sur le test** : « "
            f"{evaluation.selected} » ne bat pas « {evaluation.reference} » sur la période "
            "la plus récente. À ne pas mettre en service sans examen."
        )
    model = evaluation.metric(evaluation.selected, "test")
    gain = 1 - model / evaluation.metric(evaluation.reference, "test")
    message = (
        f"**Retenu** : « {evaluation.selected} » réduit l'erreur de {_percent(gain)} sur le "
        f"test par rapport à « {evaluation.reference} »."
    )
    # La référence est choisie sur la validation : une autre peut faire mieux sur le test.
    names = [b.name for b in evaluation.dataset.baselines]
    best = min(names, key=lambda name: evaluation.metric(name, "test"))
    if best != evaluation.reference:
        other = 1 - model / evaluation.metric(best, "test")
        if other > 0:
            message += (
                f" Face à « {best} », meilleure référence sur le test, le gain est de "
                f"{_percent(other)}."
            )
        else:
            message += f" Il ne bat toutefois pas « {best} » sur le test."
    return message


def independent_periods(evaluation: Evaluation, horizon: int) -> float:
    """Nombre approximatif de fenêtres de test sans recouvrement à cet horizon."""
    test_days = sum((f.end - f.cutoff).days for f in evaluation.folds if f.split == "test")
    return max(1.0, test_days / horizon)


def fragility(evaluation: Evaluation) -> str | None:
    """Avertit quand la mesure repose sur trop peu de périodes distinctes."""
    longest = int(evaluation.predictions["horizon"].max())
    periods = independent_periods(evaluation, longest)
    if evaluation.predictions["series_id"].nunique() > 1 or periods >= 10:
        return None
    return (
        f"**Prudence** : une seule série et des prévisions qui se recouvrent ; à J+{longest}, "
        f"le test ne compte qu'environ {periods:.0f} période(s) indépendante(s). L'écart "
        "entre méthodes et la couverture des intervalles sont fragiles."
    )


def section(evaluation: Evaluation) -> str:
    dataset = evaluation.dataset
    metrics = evaluation.metrics.pivot(index="method", columns="split", values=["wape", "mae"])
    methods = [m.name for m in dataset.baselines + dataset.candidates]
    kinds = {m.name: "référence" for m in dataset.baselines}
    comparison = _table(
        ["Méthode", "Type", "WAPE validation", "WAPE test", f"MAE test ({dataset.unit})"],
        [
            [
                name,
                kinds.get(name, "candidat"),
                _percent(metrics.at[name, ("wape", "validation")]),
                _percent(metrics.at[name, ("wape", "test")]),
                _number(metrics.at[name, ("mae", "test")]),
            ]
            for name in methods
        ],
    )
    horizons = _table(
        ["Horizon jusqu'à", "WAPE candidat", "WAPE référence", "Erreur évitée (MAE)"],
        [
            [
                f"J+{int(row.horizon_max)}",
                _percent(row.wape_model),
                _percent(row.wape_reference),
                _percent(row.value_added),
            ]
            for row in evaluation.by_horizon.itertuples()
        ],
    )
    coverage = _table(
        ["Couverture visée", "Horizon jusqu'à", "Couverture mesurée", "Largeur moyenne"],
        [
            [
                _percent(row.level),
                f"J+{int(row.horizon_max)}",
                _percent(row.coverage),
                _number(row.mean_width),
            ]
            for row in evaluation.coverage.itertuples()
        ],
    )
    test = [f for f in evaluation.folds if f.split == "test"]
    parts = [
        f"## {dataset.code} — {dataset.label}",
        verdict(evaluation),
        fragility(evaluation),
        f"Test : prévisions émises du {test[0].cutoff:%d/%m/%Y} au "
        f"{test[-1].end:%d/%m/%Y} (fin exclue).",
        comparison,
        f"### Par horizon (test, « {evaluation.selected} » contre « {evaluation.reference} »)",
        horizons,
        f"### Intervalles de « {evaluation.served} » (test)",
        coverage,
    ]
    return "\n\n".join(part for part in parts if part)


def render(evaluations: list[Evaluation], context: dict) -> str:
    parts = [f"# Évaluation des modèles — {context['tenant_id']}"]
    if context["synthetic"]:
        parts.append(SYNTHETIC_WARNING)
    parts.append(
        "WAPE = somme des erreurs absolues / somme des valeurs réelles ; plus bas est mieux. "
        "Le modèle est choisi sur la validation ; le test n'a servi à aucun choix."
    )
    parts += [section(e) for e in evaluations]
    return "\n\n".join(parts) + "\n"
