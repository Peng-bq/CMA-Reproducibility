from __future__ import annotations

import itertools
import math

import numpy as np
from scipy import stats


def paired_summary(differences: list[float] | np.ndarray) -> dict[str, float | int]:
    values = np.asarray(differences, dtype=np.float64)
    if values.ndim != 1 or values.size < 2 or not np.all(np.isfinite(values)):
        raise ValueError("differences must be a finite one-dimensional array with at least two values")
    mean = float(values.mean())
    std = float(values.std(ddof=1))
    critical = float(stats.t.ppf(0.975, df=values.size - 1))
    margin = critical * std / math.sqrt(values.size)

    permuted_means = []
    for signs in itertools.product((-1.0, 1.0), repeat=values.size):
        permuted_means.append(float((values * np.asarray(signs)).mean()))
    p_one_sided = float(np.mean(np.asarray(permuted_means) >= mean - 1e-15))
    return {
        "n": int(values.size),
        "mean": mean,
        "std": std,
        "ci95_low": mean - margin,
        "ci95_high": mean + margin,
        "sign_flip_p_one_sided": p_one_sided,
    }
