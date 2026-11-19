from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .locations import Location


@dataclass(frozen=True)
class ProfileResult:
    location: Location
    depths_m: np.ndarray
    mean: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    observed_depths_m: np.ndarray
    observed_values: np.ndarray
    observed_inside_interval: np.ndarray
