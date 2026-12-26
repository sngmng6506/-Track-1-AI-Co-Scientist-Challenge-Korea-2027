"""Value of a best-of-k submission when each design may or may not meet the specification.

Tasks 4 and 5 count only the best design of five. A design that misses the specification
scores zero and does not lower the others. The value of a set is therefore the expected
maximum over its passing members, not the chance that every member passes.

Rows are scenarios (seed, variation coefficient, model error); columns are designs.
Generic arithmetic only: no contest data, candidate coordinates or model artifacts.
"""
import numpy as np


def _gains(values, passes, weights):
    passes = np.asarray(passes)
    if passes.dtype != bool or passes.ndim != 2 or passes.size == 0:
        raise ValueError("passes must be a non-empty boolean array (scenario, design)")
    values = np.broadcast_to(np.asarray(values, dtype=float), passes.shape)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("values must be finite and non-negative")
    if weights is None:
        weights = np.full(len(passes), 1.0 / len(passes))
    else:
        weights = np.asarray(weights, dtype=float)
        if weights.shape != (len(passes),) or (weights < 0).any() or not weights.sum() > 0:
            raise ValueError("weights must be non-negative, one per scenario")
        weights = weights / weights.sum()
    return np.where(passes, values, 0.0), passes, weights


def expected_best(values, passes, members=None, weights=None):
    """Return (expected best passing value, probability that at least one member passes)."""
    gains, passes, weights = _gains(values, passes, weights)
    if members is not None:
        members = list(members)
        gains, passes = gains[:, members], passes[:, members]
    return float(weights @ gains.max(axis=1)), float(weights @ passes.any(axis=1))


def slot_worth(values, passes, members, weights=None):
    """Loss in expected best value when each member alone is removed from the set."""
    members = list(members)
    full, _ = expected_best(values, passes, members, weights)
    worth = {}
    for m in members:
        rest = [i for i in members if i != m]
        worth[m] = full - (expected_best(values, passes, rest, weights)[0] if rest else 0.0)
    return worth


def select_portfolio(values, passes, k, weights=None, required=()):
    """Exact best set of k designs, returned as (sorted members, expected best value).

    The expected maximum is monotone submodular, so the sum of the largest single additions
    bounds every completion. That bound prunes the search without losing the optimum.
    """
    gains, passes, weights = _gains(values, passes, weights)
    count = gains.shape[1]
    required = list(dict.fromkeys(int(i) for i in required))
    if not 0 < k <= count or len(required) > k or any(not 0 <= i < count for i in required):
        raise ValueError("invalid portfolio size or required members")
    best = {"value": -1.0, "set": None}

    def search(current, chosen, pool):
        value = float(weights @ current)
        if value > best["value"] + 1e-12:
            best.update(value=value, set=list(chosen))
        room = k - len(chosen)
        if room == 0 or len(pool) == 0:
            return
        added = weights @ np.maximum(gains[:, pool] - current[:, None], 0.0)
        order = np.argsort(-added, kind="stable")
        pool, added = pool[order], added[order]
        for i, design in enumerate(pool):
            if value + added[i:i + room].sum() <= best["value"] + 1e-12:
                return
            search(np.maximum(current, gains[:, design]), chosen + [int(design)], pool[i + 1:])

    start = gains[:, required].max(axis=1) if required else np.zeros(len(gains))
    search(start, required, np.array([i for i in range(count) if i not in required], dtype=int))
    members = best["set"]
    # Unused slots add no expected value; fill them with the designs most likely to pass.
    spare = sorted((i for i in range(count) if i not in members), key=lambda i: (-(weights @ passes[:, i]), i))
    members = sorted(members + spare[:k - len(members)])
    return members, best["value"]
