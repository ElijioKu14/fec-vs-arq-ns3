"""Pooling over seeds: value = total events / total trials; 95 % CI from the spread across seeds."""
from __future__ import annotations

import math

import numpy as np

# two-sided 95 % Student t quantiles
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
        10: 2.228, 12: 2.179, 15: 2.131, 19: 2.093, 20: 2.086, 30: 2.042}


def t95(df: int) -> float:
    if df in _T95:
        return _T95[df]
    keys = sorted(_T95)
    for k in keys:
        if k > df:
            return _T95[k]
    return 1.96


def pooled(per_seed: np.ndarray, events: float, trials: float) -> dict:
    """per_seed: per-seed estimates; events/trials: pooled counts.
    ci = half-width of the 95 % CI of the mean across seeds; upper = bound when events == 0."""
    per_seed = np.asarray(per_seed, float)
    n = len(per_seed)
    value = events / trials if trials else math.nan
    ci = t95(n - 1) * per_seed.std(ddof=1) / math.sqrt(n) if n > 1 else math.nan
    upper = 1.0 / trials if events == 0 and trials else math.nan
    return dict(value=value, ci=ci, upper=upper, n=n, events=events, trials=trials)
