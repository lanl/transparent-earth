"""PIT limits and KS for piecewise-uniform binned predictive distributions.

A bin with positive width spreads its probability uniformly over its interval.
A zero-width bin (a repeated edge, as `quantile_fixed` produces) is an atom:
all of its probability sits at one value. At an atom the predictive CDF jumps,
so an observation there has a PIT interval [F(y-), F(y)] rather than a single
value. KS uses the non-randomized PIT of Czado, Gneiting & Held (2009): each
observation contributes a uniform distribution over its interval. Without
atoms every interval is a point and this is the ordinary empirical KS.
"""
from __future__ import annotations

import numpy as np

from value_codecs import ContinuousBinCodec

# PIT intervals narrower than this are treated as points. Doing so moves the
# KS statistic by at most this amount and bounds the 1/width weights below.
POINT_WIDTH = 1e-8


def cdf_limits(
    probabilities: np.ndarray,
    observed: np.ndarray,
    codec: ContinuousBinCodec,
) -> tuple[np.ndarray, np.ndarray]:
    """Return predictive F(y-) and F(y) for each row; nonfinite y gives NaN."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.ndim != 2 or probabilities.shape[1] != codec.num_classes:
        raise ValueError(
            f"{codec.name}: expected probabilities of shape (n, {codec.num_classes}), "
            f"got {probabilities.shape}"
        )
    # Normalize exactly as ContinuousBinCodec.encode does, so an observation the
    # codec assigns to a zero-width bin is evaluated at that atom.
    values = np.asarray(observed, dtype=np.float32).reshape(-1)
    if values.size != probabilities.shape[0]:
        raise ValueError(f"{codec.name}: {values.size} observations for {probabilities.shape[0]} rows")
    encoded = np.asarray((values - codec.value_mean) / codec.value_std, dtype=np.float64)[:, None]
    edges = np.asarray(codec.bin_edges, dtype=np.float64)
    lower, width = edges[:-1], np.diff(edges)
    if not np.isfinite(edges).all() or (width < 0).any():
        raise ValueError(f"{codec.name}: bin edges must be finite and nondecreasing")
    positive = width > 0
    below = np.empty_like(probabilities)
    below[:, positive] = np.clip((encoded - lower[positive]) / width[positive], 0.0, 1.0)
    below[:, ~positive] = encoded > lower[~positive]
    left = (probabilities * below).sum(axis=1)
    atom = (probabilities[:, ~positive] * (encoded == lower[~positive])).sum(axis=1)
    missing = ~np.isfinite(encoded[:, 0])
    left[missing] = np.nan
    return np.clip(left, 0.0, 1.0), np.clip(left + atom, 0.0, 1.0)


def nonrandomized_ks(cdf_left: np.ndarray, cdf_right: np.ndarray) -> float:
    """Exact sup |Fbar(u) - u|, Fbar the mean of Uniform[left_i, right_i] CDFs."""
    left = np.asarray(cdf_left, dtype=np.float64).reshape(-1)
    right = np.asarray(cdf_right, dtype=np.float64).reshape(-1)
    if left.shape != right.shape or not left.size:
        raise ValueError("PIT limits must be nonempty and of equal length")
    if not (np.isfinite(left).all() and np.isfinite(right).all()):
        raise ValueError("PIT limits must be finite")
    if (left < 0).any() or (right > 1).any() or (left > right).any():
        raise ValueError("PIT limits must satisfy 0 <= left <= right <= 1")
    ramp = right - left >= POINT_WIDTH
    points = np.sort(left[~ramp])
    ramp_left, ramp_right = left[ramp], right[ramp]
    weight = 1.0 / (ramp_right - ramp_left)
    by_left, by_right = np.argsort(ramp_left), np.argsort(ramp_right)

    def prefix(values: np.ndarray) -> np.ndarray:
        return np.concatenate(([0.0], np.cumsum(values)))

    # Each ramp contributes (u - left) * weight between its limits and 1 after.
    started_weight = prefix(weight[by_left])
    started_offset = prefix((ramp_left * weight)[by_left])
    finished_weight = prefix(weight[by_right])
    finished_offset = prefix((ramp_left * weight)[by_right])
    sorted_left, sorted_right = ramp_left[by_left], ramp_right[by_right]

    # Fbar is linear between breakpoints, so the supremum is at a breakpoint,
    # approached from the left or attained (point masses make Fbar jump).
    u = np.unique(np.concatenate(([0.0, 1.0], left, right)))
    started = np.searchsorted(sorted_left, u, side="right")
    finished = np.searchsorted(sorted_right, u, side="right")
    ramps = (
        u * (started_weight[started] - finished_weight[finished])
        - (started_offset[started] - finished_offset[finished])
        + finished
    )
    ramps = np.clip(ramps, finished, started)
    n = left.size
    at = (np.searchsorted(points, u, side="right") + ramps) / n
    before = (np.searchsorted(points, u, side="left") + ramps) / n
    return float(np.max(np.maximum(np.abs(at - u), np.abs(before - u))))
