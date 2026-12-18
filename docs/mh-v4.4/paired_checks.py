"""Numerical checks for the score comparisons in Methods S4, S5 and S8.

Use one paired row per observation, aligned by the same key and in the same
order. Call each function separately for each evaluation stratum. Missing and
non-finite values are rejected. No weights, training data or file I/O are used.
"""

from math import fsum, isfinite, sqrt


def _paired(*vectors):
    arrays = tuple(tuple(map(float, vector)) for vector in vectors)
    if not arrays[0] or len({len(a) for a in arrays}) != 1:
        raise ValueError("Expected nonempty paired vectors of equal length")
    if not all(isfinite(x) for a in arrays for x in a):
        raise ValueError("All scores must be finite")
    return arrays


def _mean(values):
    if all(value == values[0] for value in values):
        return values[0]
    return fsum(values) / len(values)


def _rms(values):
    return sqrt(fsum(x * x for x in values) / len(values))


def score_checks(observed, predicted):
    """Return fold-level diagnostics for a fixed prediction vector (S4, S8).

    Raw scores and the oracle offset use the original units. The oracle adds
    mean(observed - predicted) to each prediction on this same query set.
    Both the oracle and the query-mean constant use query labels. Neither is
    a prospective anchor-based prediction.

    Scaled errors compare independently centred vectors divided by their own
    population standard deviations. Scaled R-squared equals one minus this
    dimensionless mean squared error. Undefined metrics are returned as None.
    """
    y, p = _paired(observed, predicted)
    ybar, pbar = _mean(y), _mean(p)
    yc = [x - ybar for x in y]
    pc = [v - pbar for v in p]
    sy, sp = _rms(yc), _rms(pc)
    raw = _rms([v - x for x, v in zip(y, p)])
    oracle = _rms([v - x for x, v in zip(yc, pc)])
    scaled = None
    if sy and sp:
        scaled = _rms([v / sp - x / sy for x, v in zip(yc, pc)])
    return {
        "n": len(y),
        "raw_rmse": raw,
        "raw_r2": 1 - (raw / sy) ** 2 if sy else None,
        "query_mean_rmse": sy,
        "oracle_offset": ybar - pbar,
        "oracle_rmse": oracle,
        "scaled_rmse": scaled,
        "scaled_r2": 1 - scaled ** 2 if scaled is not None else None,
    }


def direction_checks(observed_change, predicted_change):
    """Check paired differences with a common orientation (S5, S8).

    Only nonzero observed changes enter directional agreement. A predicted
    tie earns no directional hit. The majority count uses the more frequent
    observed sign in this sample. The separate decrease/nondecrease tally
    compares strict negativity over all rows, so an observed zero and a
    predicted increase belong to the same class. Both MAEs include ties.
    """
    y, p = _paired(observed_change, predicted_change)
    npos = sum(x > 0 for x in y)
    nneg = sum(x < 0 for x in y)
    total = npos + nneg
    hits = sum((x < 0 and v < 0) or (x > 0 and v > 0) for x, v in zip(y, p))
    majority = max(npos, nneg)
    return {
        "n": len(y),
        "observed_ties": len(y) - total,
        "predicted_ties": sum(v == 0 for v in p),
        "direction_n": total,
        "direction_hits": hits,
        "direction_rate": hits / total if total else None,
        "majority_hits": majority,
        "majority_rate": majority / total if total else None,
        "decrease_nondecrease_hits": sum((x < 0) == (v < 0) for x, v in zip(y, p)),
        "model_mae": _mean([abs(v - x) for x, v in zip(y, p)]),
        "zero_change_mae": _mean([abs(x) for x in y]),
    }


def positional_checks(a_terminal, a_internal, b_terminal, b_internal,
                      relative_scales=(0.5, 1.0, 2.0)):
    """Return component changes and scale sensitivity for aligned pairs (S5, S8).

    On each surface, delta = terminal score minus internal score. Lower
    scores are favourable. At a positive ratio r of the B slope to the A
    slope, the relative contrast, in units of the A slope, is delta_A
    minus r times delta_B. A positive value favours B relative to A.

    Additive offsets cancel within surfaces. If both deltas have the same
    nonzero sign, the contrast changes sign at delta_A / delta_B. Opposing
    signs, a single zero and two zeros are distinguished explicitly.
    """
    vectors = _paired(a_terminal, a_internal, b_terminal, b_internal)
    scales = tuple(map(float, relative_scales))
    if not scales or not all(isfinite(k) and k > 0 for k in scales):
        raise ValueError("Relative scales must be finite and strictly positive")
    rows = []
    for at, ai, bt, bi in zip(*vectors):
        a, b = at - ai, bt - bi
        if a == 0 and b == 0:
            pattern = "both_zero"
        elif a == 0 or b == 0:
            pattern = "one_zero"
        elif (a < 0) == (b < 0):
            pattern = "same_direction"
        else:
            pattern = "opposite_directions"
        rows.append({
            "delta_a": a,
            "delta_b": b,
            "contrast": a - b,
            "pattern": pattern,
            "positive_breakpoint": a / b if pattern == "same_direction" else None,
            "contrast_by_scale": {k: a - k * b for k in scales},
        })
    return rows
