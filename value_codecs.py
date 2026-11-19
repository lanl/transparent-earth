from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ContinuousBinCodec:
    name: str
    bin_edges: np.ndarray
    value_mean: float = 0.0
    value_std: float = 1.0

    @classmethod
    def from_values(
        cls,
        name: str,
        values: np.ndarray,
        n_bins: int,
        strategy: str = "quantile",
        bin_range: tuple[float, float] | None = None,
    ) -> "ContinuousBinCodec":
        values = np.asarray(values, dtype=np.float64)
        values = values[np.isfinite(values)]
        if values.size == 0:
            raise ValueError(f"{name}: cannot fit bins from empty values")

        value_mean = 0.0
        value_std = 1.0
        if strategy in {"quantile", "quantile_fixed"}:
            quantiles = np.linspace(0.0, 1.0, n_bins + 1)
            edges = np.quantile(values, quantiles)
            if strategy == "quantile":
                edges = np.unique(edges)
            if np.unique(edges).size < 2:
                raise ValueError(f"{name}: quantile bins collapsed to one value")
        elif strategy == "linear":
            lo = float(values.min()) if bin_range is None else float(bin_range[0])
            hi = float(values.max()) if bin_range is None else float(bin_range[1])
            if lo == hi:
                raise ValueError(f"{name}: cannot build linear bins for constant values")
            edges = np.linspace(lo, hi, n_bins + 1)
        elif strategy == "normalized_linear":
            value_mean = float(values.mean())
            value_std = float(values.std() + 1e-6)
            lo, hi = (-8.0, 8.0) if bin_range is None else (float(bin_range[0]), float(bin_range[1]))
            if lo == hi:
                raise ValueError(f"{name}: cannot build normalized_linear bins for empty range")
            edges = np.linspace(lo, hi, n_bins + 1)
        else:
            raise ValueError(f"{name}: unknown bin strategy {strategy!r}")

        return cls(name=name, bin_edges=edges.astype(np.float32), value_mean=value_mean, value_std=value_std)

    @property
    def num_classes(self) -> int:
        return len(self.bin_edges) - 1

    @property
    def bin_centers(self) -> np.ndarray:
        encoded_centers = (self.bin_edges[:-1] + self.bin_edges[1:]) / 2.0
        return encoded_centers * self.value_std + self.value_mean

    def encode(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float32)
        encoded_values = (values - self.value_mean) / self.value_std
        class_ids = np.searchsorted(self.bin_edges[1:-1], encoded_values, side="right")
        return np.clip(class_ids, 0, self.num_classes - 1).astype(np.int64)

    def encode_two_hot(
        self,
        values: np.ndarray,
        periodic_period: float | None = None,
    ) -> np.ndarray:
        """Encode interpolation weights as lower-bin index plus upper weight."""
        values = np.asarray(values, dtype=np.float32)
        centers = self.bin_centers.astype(np.float32, copy=False)
        if centers.size == 1:
            return np.zeros(values.shape, dtype=np.float32)
        interpolation_centers = centers
        interpolation_values = values
        max_upper = centers.size - 1
        if periodic_period is not None:
            period = float(periodic_period)
            if not np.isfinite(period) or period <= 0.0:
                raise ValueError("periodic_period must be finite and positive")
            interpolation_values = np.remainder(values, period)
            interpolation_values = np.where(
                interpolation_values < centers[0],
                interpolation_values + period,
                interpolation_values,
            )
            interpolation_centers = np.concatenate(
                [centers, np.asarray([centers[0] + period], dtype=np.float32)]
            )
            max_upper = centers.size
        upper = np.searchsorted(
            interpolation_centers, interpolation_values, side="left"
        )
        upper = np.clip(upper, 1, max_upper)
        lower = upper - 1
        width = interpolation_centers[upper] - interpolation_centers[lower]
        upper_weight = np.divide(
            interpolation_values - interpolation_centers[lower],
            width,
            out=np.zeros(values.shape, dtype=np.float32),
            where=width > 0,
        )
        upper_weight = np.clip(upper_weight, 0.0, 1.0)
        return (lower + upper_weight).astype(np.float32)

    def summarize_pmf(self, pmf: np.ndarray, interval: float = 0.9) -> dict[str, Any]:
        pmf = np.asarray(pmf, dtype=np.float64)
        centers = self.bin_centers.astype(np.float64)
        mean = pmf @ centers
        cdf = np.cumsum(pmf, axis=-1)
        alpha = (1.0 - interval) / 2.0

        def percentile(prob: float) -> np.ndarray:
            idx = (cdf >= prob).argmax(axis=-1)
            return centers[idx]

        return {
            "mean": mean,
            "lower": percentile(alpha),
            "upper": percentile(1.0 - alpha),
        }


@dataclass(frozen=True)
class CategoricalCodec:
    name: str
    categories: tuple[str, ...]

    @classmethod
    def from_values(cls, name: str, values: np.ndarray) -> "CategoricalCodec":
        labels = np.asarray(values).astype(str)
        categories = tuple(sorted(set(labels.tolist())))
        if not categories:
            raise ValueError(f"{name}: cannot fit categories from empty values")
        return cls(name=name, categories=categories)

    @property
    def num_classes(self) -> int:
        return len(self.categories)

    def encode(self, values: np.ndarray) -> np.ndarray:
        mapping = {value: idx for idx, value in enumerate(self.categories)}
        labels = np.asarray(values).astype(str)
        return np.asarray([mapping[value] for value in labels], dtype=np.int64)

    def summarize_pmf(self, pmf: np.ndarray, interval: float = 0.9) -> dict[str, Any]:
        del interval
        pmf = np.asarray(pmf, dtype=np.float64)
        top = pmf.argmax(axis=-1)
        confidence = pmf.max(axis=-1)
        return {
            "label": np.asarray(self.categories, dtype=object)[top],
            "confidence": confidence,
        }
