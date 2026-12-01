"""Flux aléatoires nommés et indépendants, dérivés d'une graine unique.

Chaque usage a son propre flux : modifier un paramètre (choc de change, délai
client…) ne décale pas les tirages des autres processus. Deux scénarios de même
graine sont donc comparables toutes choses égales par ailleurs.
"""

import hashlib

import numpy as np


def stream(seed: int, name: str) -> np.random.Generator:
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    key = int.from_bytes(digest[:8], "little")
    return np.random.default_rng(np.random.SeedSequence([seed, key]))
