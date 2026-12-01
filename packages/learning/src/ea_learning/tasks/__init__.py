"""Un module par modèle du catalogue : chacun construit son jeu d'apprentissage."""

from . import cash, sales, workload

BUILDERS = {"sales": sales.build, "workload": workload.build, "cash": cash.build}
