"""Bootstrap confidence intervals over melodies (used by report.py; also by listening.py, future work).

Why melodies: the unit we sampled is the melody (several outputs per melody are correlated), so we
resample melodies with replacement and recompute the statistic (a cluster bootstrap). No scipy needed.
"""
from typing import Dict

import numpy as np

from src.config import SEED

N_BOOT = 2000


def melody_means(values: Dict[str, list]) -> np.ndarray:
    """{melody id: [per-output values, NaN allowed]} -> per-melody means (NaN if a melody has none)."""
    out = []
    for v in values.values():
        v = np.asarray(v, dtype=float)
        v = v[~np.isnan(v)]
        out.append(v.mean() if len(v) else np.nan)
    return np.asarray(out)


def bootstrap_ci(per_unit: np.ndarray, n_boot: int = N_BOOT, alpha: float = 0.05) -> Dict[str, float]:
    """Mean over units and its percentile bootstrap (1 - alpha) CI. NaN units are ignored."""
    x = per_unit[~np.isnan(per_unit)]
    if len(x) == 0:
        return {"mean": np.nan, "lo": np.nan, "hi": np.nan, "n": 0}
    rng = np.random.default_rng(SEED)
    boots = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    return {"mean": float(x.mean()), "lo": float(np.quantile(boots, alpha / 2)),
            "hi": float(np.quantile(boots, 1 - alpha / 2)), "n": int(len(x))}


def paired_bootstrap(a: Dict[str, list], b: Dict[str, list], n_boot: int = N_BOOT) -> Dict[str, float]:
    """Mean of (A - B) over melodies both methods have a value for, its 95% CI, and a two-sided
    bootstrap p-value (how often the resampled mean difference falls on the other side of 0)."""
    common = [k for k in a if k in b]
    ma = melody_means({k: a[k] for k in common})
    mb = melody_means({k: b[k] for k in common})
    d = ma - mb
    d = d[~np.isnan(d)]
    if len(d) == 0:
        return {"diff": np.nan, "lo": np.nan, "hi": np.nan, "p": np.nan, "n": 0}
    rng = np.random.default_rng(SEED)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return {"diff": float(d.mean()), "lo": float(np.quantile(boots, 0.025)),
            "hi": float(np.quantile(boots, 0.975)), "p": float(min(1.0, p)), "n": int(len(d))}
