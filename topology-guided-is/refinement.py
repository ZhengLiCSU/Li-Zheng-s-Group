"""Sequential refinement of first-passage indicators (Algorithm 2)."""

from operator import index

import numpy as np


def _bounds(m, k):
    """Extremal probabilities that two of m inputs share one of k cells (18)."""
    u = m // k
    pairs = m * (m - 1.0)
    return u * (2 * m - k * (u + 1)) / pairs, (m - k + 1) * (m - k) / pairs


def _allocation(counts, budget):
    """Return mean cell counts and interpolation weights for the two strata."""
    near = round(0.8 * budget)
    nominal = np.array([budget - near, near], dtype=float)
    n = int(counts.sum())
    if nominal.min() < 1 or 1 / nominal.min() > _bounds(n, budget)[1] + 1e-14:
        raise ValueError(f"Cannot allocate {budget} cells among {n} inputs "
                         "with the prescribed pair probabilities.")

    # The nominal counts are integers, so Eq. (16) reduces to 1/g.
    target = 1 / nominal
    lower = counts.astype(float)
    upper = lower.copy()
    for i, m in enumerate(counts):
        if m > 1:
            k = np.arange(1, m + 1)
            lo, hi = _bounds(m, k)
            lower[i] = np.interp(-target[i], -lo, k)
            upper[i] = np.interp(-target[i], -hi, k)

    # Empty strata and singletons have fixed counts. Distribute the remainder
    # in proportion to the slack in the feasible intervals (Section 3.2).
    means = np.clip(nominal, lower, upper)
    residual = budget - means.sum()
    slack = upper - means if residual >= 0 else means - lower
    if slack.sum() > 1e-13:
        means += residual * slack / slack.sum()
    means = np.clip(means, lower, upper)

    mix = np.zeros(2)
    for i, m in enumerate(counts):
        if m <= 1:
            continue
        k = int(means[i])
        frac = means[i] - k
        lo, hi = _bounds(m, k)
        if k < m:
            next_lo, next_hi = _bounds(m, k + 1)
            lo = lo * (1 - frac) + next_lo * frac
            hi = hi * (1 - frac) + next_hi * frac
        if hi - lo > 1e-14:
            mix[i] = np.clip((target[i] - lo) / (hi - lo), 0, 1)
    return means, mix


def _pairs(m, k, cap):
    """Maximum ordered pair count for k nonempty cells of capacity cap."""
    full, extra = divmod(m - k, cap - 1)
    return full * cap * (cap - 1) + extra * (extra + 1)


def _cell_sizes(m, k, mix, draw):
    """Mix adjacent partitions to match the target expected pair count."""
    u, remainder = divmod(m, k)
    balanced = np.full(k, u, dtype=int)
    balanced[:remainder] += 1
    minimum = u * (2 * m - k * (u + 1))
    maximum = (m - k) * (m - k + 1)
    target = minimum + mix * (maximum - minimum)
    if target <= minimum:
        return balanced

    # Find the smallest capacity attaining the target. The preceding
    # partition is balanced if the capacity cannot be reduced further.
    smallest = (m + k - 1) // k
    left, right = smallest, m - k + 1
    while left < right:
        mid = (left + right) // 2
        if _pairs(m, k, mid) >= target:
            right = mid
        else:
            left = mid + 1
    cap = left
    low = minimum if cap == smallest else _pairs(m, k, cap - 1)
    high = _pairs(m, k, cap)
    if draw >= (target - low) / (high - low):
        if cap == smallest:
            return balanced
        cap -= 1

    full, extra = divmod(m - k, cap - 1)
    sizes = np.ones(k, dtype=int)
    sizes[:full] = cap
    if extra:
        sizes[full] += extra
    return sizes


def _partition(strata, budget, rng):
    """Randomly assign inputs to exactly budget nonempty cells."""
    counts = np.bincount(strata, minlength=2)
    means, mix = _allocation(counts, budget)
    cumulative = np.r_[0.0, means.cumsum()]
    cumulative[-1] = budget
    cells = np.diff(np.floor(cumulative + rng.random())).astype(int)
    sizes = np.concatenate([
        _cell_sizes(int(counts[i]), int(cells[i]), mix[i], rng.random())
        for i in np.flatnonzero(counts)
    ])
    perm = rng.permutation(len(strata))
    order = perm[np.argsort(strata[perm], kind="stable")]
    group = np.empty(len(strata), dtype=int)
    group[order] = np.repeat(np.arange(budget), sizes)
    return group


def _select(distance, weight, correction, budget, rng):
    """Choose one representative per cell by exponential waiting times."""
    group = _partition((distance <= 1).astype(int), budget, rng)

    # In Eq. (42) the optimized forest factor L* is 1/w. In Eq. (12)
    # the accumulated weight is w times the inverse continuation factors.
    priority = (0.10 + np.exp(-6 * distance)) * (1.0 / weight)
    rates = priority * weight * correction
    if not np.all(np.isfinite(rates) & (rates > 0)):
        raise FloatingPointError("Selection rates must be finite and positive.")
    chance = rates / np.bincount(group, weights=rates)[group]
    if np.any(chance <= 0):
        raise FloatingPointError("A continuation probability vanished.")
    times = rng.exponential(size=len(group)) / rates
    order = np.argsort(group, kind="stable")
    starts = np.r_[0, np.bincount(group).cumsum()[:-1]]
    first = np.minimum.reduceat(times[order], starts)
    winners = order[times[order] == first[group[order]]]
    if len(winners) != budget:
        raise FloatingPointError("No unique first arrival in a cell.")
    return winners, chance[winners]


def refine(z, weights, seed, response, limits, sizes, bandwidths=(0.140, 0.024, 0.0011)):
    """Estimate crossing probabilities using nested, fixed-size samples.

    z contains one input per row, with nominal-to-proposal density ratios
    in weights. Pass the same nonnegative seed used to draw the initial
    sample. sizes starts with len(z) and gives the number evaluated at
    each level. Each transition uses one bandwidth in response units.

    response(rows, level) returns two vectors, the adjusted and raw peaks.
    At the last level both vectors should contain the high-fidelity peaks.

    The returned terms have one row per level and one column per limit.
    Their column sums give probability. keep{j} indexes the current sample
    and chance{j} gives the corresponding conditional selection probabilities.
    selected indexes the original rows and terminal_weights holds their corrected weights.
    """
    z = np.asarray(z)
    weights = np.asarray(weights, dtype=float)
    limits = np.asarray(limits, dtype=float)
    sizes = tuple(index(n) for n in sizes)
    bandwidths = np.asarray(bandwidths, dtype=float)
    seed = index(seed)
    if seed < 0:
        raise ValueError("seed must be nonnegative.")
    if not sizes or sizes[0] != len(z) or min(sizes) < 1 or np.any(np.diff(sizes) >= 0):
        raise ValueError("sizes must decrease from len(z) and remain positive.")
    if weights.shape != (len(z),) or not np.all(np.isfinite(weights) & (weights > 0)):
        raise ValueError("Supply one finite positive weight per input.")
    if limits.ndim != 1 or not limits.size or not np.isfinite(limits).all():
        raise ValueError("limits must be a nonempty vector of finite thresholds.")
    if bandwidths.shape != (len(sizes) - 1,) or not np.all(
        np.isfinite(bandwidths) & (bandwidths > 0)
    ):
        raise ValueError("Supply one finite positive bandwidth per transition.")

    rows = np.arange(len(z))
    correction = np.ones(len(z))
    previous = np.zeros((len(z), len(limits)))
    previous_raw = None
    terms = np.empty((len(sizes), len(limits)))
    result = {}
    for j, n in enumerate(sizes):
        peak, raw = (np.asarray(y, dtype=float) for y in response(z[rows], j))
        if any(y.shape != (n,) or not np.isfinite(y).all() for y in (peak, raw)):
            raise ValueError(f"Expected two finite peak vectors of length {n} at level {j}.")
        terminal = j == len(sizes) - 1
        if terminal:
            peak = raw
        indicator = (peak[:, None] >= limits).astype(float)
        adjusted_weights = weights[rows] * correction
        # Every increment uses the original denominator N in Eq. (13).
        terms[j] = (adjusted_weights[:, None] * (indicator - previous) / len(z)).sum(axis=0)
        if terminal:
            break

        band = bandwidths[j]
        if previous_raw is not None:
            band = band + 0.25 * np.abs(previous_raw - raw)
        distance = np.min(np.abs(peak[:, None] - limits), axis=1) / band
        rng = np.random.default_rng([2 * seed + 1, 303011, j])
        keep, chance = _select(distance, weights[rows], correction, sizes[j + 1], rng)
        result[f"keep{j}"] = keep
        result[f"chance{j}"] = chance
        rows = rows[keep]
        correction = correction[keep] / chance
        previous = indicator[keep]
        previous_raw = raw[keep]

    result.update(probability=terms.sum(axis=0), terms=terms, selected=rows, terminal_weights=adjusted_weights)
    return result
