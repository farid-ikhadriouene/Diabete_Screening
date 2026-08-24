"""Calcul statistique simple réutilisé dans le Bloc 2."""

import numpy as np


def weighted_mean(values, weights) -> float:
    """Calcule une moyenne pondérée en ignorant les valeurs indisponibles."""
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)

    if not mask.any():
        return float("nan")

    return float(np.average(values[mask], weights=weights[mask]))
