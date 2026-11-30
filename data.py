from __future__ import annotations

import bisect
from dataclasses import dataclass
import hashlib
import multiprocessing as mp
import os
import time
from typing import Any

import numpy as np
import pandas as pd
from pykdtree.kdtree import KDTree
import torch
from torch.utils.data import Dataset, get_worker_info

from badbatch.schema import CONTEXT_SELECTION_MODES
from modality_catalog import (
    ROW_METADATA_FALLBACK_KEY,
    normalize_row_metadata_value,
    row_metadata_key,
)
from global_context import GlobalRowPool
from value_codecs import CategoricalCodec, ContinuousBinCodec
from spatial_index_service import (
    BACKEND_IN_PROCESS,
    BACKEND_NODE_LOCAL,
    NodeLocalSpatialIndexClient,
    context_index_key,
)


EARTH_RADIUS_M = 6_371_000.0
LOCAL_CONTEXT_SELECTION_MODES = ("nearest", "random", "farthest")
DEFAULT_LOCAL_CONTEXT_SELECTION_PROBS = {"nearest": 1.0, "random": 0.0, "farthest": 0.0}
PointCountSetting = int | tuple[int, ...]
PositiveIntSetting = int | tuple[int, ...]
BLOCK_SPLIT_NAMES = ("train", "val", "test")
BLOCK_SPLIT_TO_CODE = {name: index for index, name in enumerate(BLOCK_SPLIT_NAMES)}
QUERY_ROW_SAMPLING_MODES = ("with_replacement", "shuffled_without_replacement")
TARGET_CONTEXT_GROUP_KINDS = ("exact_lat_lon",)
CONTEXT_POLICIES = ("full", "no_target", "target_only")


def resolve_allowed_context_modality_ids(
    modality_names: list[str] | tuple[str, ...],
    excluded_context_modalities: list[tuple[str, ...]],
    context_policies: list[str] | tuple[str, ...],
) -> tuple[tuple[int, ...], ...]:
    """Resolve directional per-target exclusions into context modality IDs."""
    name_to_id = {name: index for index, name in enumerate(modality_names)}
    allowed_by_target: list[tuple[int, ...]] = []
    for target_id, (target_name, excluded_names, context_policy) in enumerate(
        zip(
            modality_names,
            excluded_context_modalities,
            context_policies,
            strict=True,
        )
    ):
        unknown = sorted(set(excluded_names) - set(name_to_id))
        if unknown:
            raise ValueError(
                f"{target_name}: exclude_context_modalities contains unknown "
                f"modalities: {unknown}"
            )
        excluded_ids = {name_to_id[name] for name in excluded_names}
        if context_policy == "no_target":
            policy_ids = {
                modality_id
                for modality_id in range(len(modality_names))
                if modality_id != target_id
            }
        elif context_policy == "target_only":
            policy_ids = {target_id}
        else:
            policy_ids = set(range(len(modality_names)))
        allowed_ids = tuple(sorted(policy_ids - excluded_ids))
        if not allowed_ids:
            raise ValueError(
                f"{target_name}: context policy {context_policy!r} and "
                "exclude_context_modalities leave no eligible context modalities"
            )
        allowed_by_target.append(allowed_ids)
    return tuple(allowed_by_target)


def _format_seconds(seconds: float) -> str:
    return f"{seconds:.3f}s"


class _Timer:
    def __init__(self, label: str, enabled: bool):
        self.label = label
        self.enabled = enabled
        self.start = 0.0

    def __enter__(self) -> "_Timer":
        self.start = time.perf_counter()
        if self.enabled:
            print(f"[data] start {self.label}", flush=True)
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if self.enabled:
            elapsed = time.perf_counter() - self.start
            print(f"[data] done {self.label} elapsed={_format_seconds(elapsed)}", flush=True)


def normalize_point_count_setting(
    value: int | list[int] | tuple[int, ...] | None,
    *,
    name: str,
    allow_zero: bool = False,
) -> PointCountSetting | None:
    if value is None:
        return None
    minimum = 0 if allow_zero else 1
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer or a non-empty list of integers")
    if isinstance(value, int):
        if value < minimum:
            qualifier = "non-negative" if allow_zero else "positive"
            raise ValueError(f"{name} must be {qualifier}")
        return int(value)
    if not isinstance(value, (list, tuple)) or len(value) == 0:
        raise ValueError(f"{name} must be an integer or a non-empty list of integers")
    normalized = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(f"{name} list values must be integers")
        if item < minimum:
            qualifier = "non-negative" if allow_zero else "positive"
            raise ValueError(f"{name} list values must be {qualifier}")
        normalized.append(int(item))
    return tuple(normalized)


def max_point_count(value: PointCountSetting | None) -> int | None:
    if value is None:
        return None
    return value if isinstance(value, int) else max(value)


def sample_point_count(
    value: PointCountSetting | None,
    rng: np.random.Generator | None,
) -> int | None:
    if value is None or isinstance(value, int):
        return value
    if rng is None:
        return max(value)
    return int(rng.choice(value))


def normalize_positive_int_setting(
    value: int | list[int] | tuple[int, ...],
    *,
    name: str,
) -> PositiveIntSetting:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer or a non-empty list of positive integers")
    if isinstance(value, int):
        if value <= 0:
            raise ValueError(f"{name} must be positive")
        return int(value)
    if not isinstance(value, (list, tuple)) or len(value) == 0:
        raise ValueError(f"{name} must be a positive integer or a non-empty list of positive integers")
    normalized = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(f"{name} list values must be integers")
        if item <= 0:
            raise ValueError(f"{name} list values must be positive")
        normalized.append(int(item))
    return tuple(normalized)


def sample_positive_int(
    value: PositiveIntSetting,
    rng: np.random.Generator | None,
) -> int:
    if rng is None:
        return 1
    if isinstance(value, int):
        return value
    return int(rng.choice(value))


def context_point_limits(
    context_points: int,
    target_context_points: PointCountSetting | None,
    target_id: int,
    context_modality_ids: list[int],
    context_points_per_modality: PointCountSetting | None = None,
    context_points_by_modality: dict[int, PointCountSetting] | None = None,
    rng: np.random.Generator | None = None,
) -> dict[int, int]:
    if not context_modality_ids:
        return {}

    target_limit = sample_point_count(target_context_points, rng)
    if context_points_per_modality is not None:
        sampled_ids = [
            modality_id
            for modality_id in context_modality_ids
            if target_limit is None or modality_id != target_id
        ]
        overrides = context_points_by_modality or {}
        if isinstance(context_points_per_modality, tuple) and rng is not None:
            sampled_limits = rng.choice(
                context_points_per_modality,
                size=len(sampled_ids),
            ).tolist()
        else:
            sampled_limits = [
                sample_point_count(context_points_per_modality, rng)
                for _ in sampled_ids
            ]
        # Keep the ordinary modalities on the existing vectorized RNG path;
        # only the uncommon overrides need an additional scalar draw. This
        # avoids turning a ~200-modality batch into ~200 Python RNG calls.
        for position, modality_id in enumerate(sampled_ids):
            override = overrides.get(modality_id)
            if override is not None:
                sampled_limits[position] = sample_point_count(override, rng)
        limits = {
            modality_id: int(limit)
            for modality_id, limit in zip(
                sampled_ids, sampled_limits, strict=True
            )
        }
        if target_limit is not None and target_id in context_modality_ids:
            limits[target_id] = target_limit
        # Preserve the caller-provided modality order for deterministic consumers.
        limits = {
            modality_id: limits[modality_id]
            for modality_id in context_modality_ids
        }
        return limits

    other_ids = [
        modality_id for modality_id in context_modality_ids if modality_id != target_id
    ]
    if target_limit is None or target_id not in context_modality_ids or not other_ids:
        per_modality = max(1, int(np.ceil(context_points / len(context_modality_ids))))
        return {modality_id: per_modality for modality_id in context_modality_ids}

    other_points = context_points - target_limit
    per_other_modality = int(np.ceil(other_points / len(other_ids))) if other_points else 0
    return {
        modality_id: target_limit if modality_id == target_id else per_other_modality
        for modality_id in context_modality_ids
    }


def select_context_indices(
    modality_ids: np.ndarray,
    context_points: int,
    target_context_points: int | None,
    target_id: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if len(modality_ids) <= context_points:
        return np.arange(len(modality_ids))

    target_indices = np.flatnonzero(modality_ids == target_id)
    other_indices = np.flatnonzero(modality_ids != target_id)
    if (
        target_context_points is None
        or target_indices.size == 0
        or other_indices.size == 0
    ):
        return rng.choice(len(modality_ids), size=context_points, replace=False)

    selected_target = (
        target_indices
        if len(target_indices) <= target_context_points
        else rng.choice(target_indices, size=target_context_points, replace=False)
    )
    other_count = context_points - len(selected_target)
    selected_other = rng.choice(
        other_indices,
        size=other_count,
        replace=False,
    )
    return np.concatenate([selected_target, selected_other])


def normalize_local_context_selection_probs(raw: dict[str, float] | None) -> dict[str, float]:
    if raw is None:
        return dict(DEFAULT_LOCAL_CONTEXT_SELECTION_PROBS)
    if not isinstance(raw, dict):
        raise TypeError("local_context_selection_probs must be a mapping")
    unknown = sorted(set(raw) - set(LOCAL_CONTEXT_SELECTION_MODES))
    if unknown:
        raise ValueError(f"unknown local_context_selection_probs keys: {unknown}")

    probs = {}
    for mode in LOCAL_CONTEXT_SELECTION_MODES:
        value = float(raw.get(mode, 0.0))
        if not np.isfinite(value) or value < 0.0:
            raise ValueError("local_context_selection_probs values must be finite and non-negative")
        probs[mode] = value

    total = sum(probs.values())
    if total <= 0.0:
        raise ValueError("local_context_selection_probs must contain a positive probability")
    return {mode: value / total for mode, value in probs.items()}


def normalize_target_local_context_selection_probs(
    general_probs: dict[str, float],
    raw: dict[str, float] | None,
) -> dict[str, float]:
    if raw is None:
        return dict(general_probs)
    return normalize_local_context_selection_probs(raw)


def normalize_target_context_groups(
    raw: dict[str, Any] | None,
    modality_names: list[str] | tuple[str, ...],
) -> dict[str, dict[str, str]]:
    """Validate optional per-target group exclusion settings.

    Group exclusion is a context-selection intervention. It deliberately does
    not alter table preprocessing, codecs, splits, or model inputs.
    """
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise TypeError("target_context_groups must be a mapping")
    unknown_modalities = sorted(set(raw) - set(modality_names))
    if unknown_modalities:
        raise ValueError(
            "target_context_groups contains unknown modalities: "
            f"{unknown_modalities}"
        )
    normalized: dict[str, dict[str, str]] = {}
    for modality, value in raw.items():
        if not isinstance(value, dict):
            raise TypeError(
                f"target_context_groups.{modality} must be a mapping"
            )
        unknown = sorted(set(value) - {"kind", "local_search"})
        if unknown:
            raise ValueError(
                f"target_context_groups.{modality} has unknown settings: {unknown}"
            )
        kind = str(value.get("kind", ""))
        if kind not in TARGET_CONTEXT_GROUP_KINDS:
            raise ValueError(
                f"target_context_groups.{modality}.kind must be one of "
                f"{list(TARGET_CONTEXT_GROUP_KINDS)}"
            )
        local_search = str(value.get("local_search", "one_shot_upper"))
        if local_search != "one_shot_upper":
            raise ValueError(
                f"target_context_groups.{modality}.local_search must be "
                "'one_shot_upper'"
            )
        normalized[modality] = {
            "kind": kind,
            "local_search": local_search,
        }
    return normalized


def exact_lat_lon_group_keys(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Return stable exact-coordinate group keys for float32 table positions."""
    lat_bits = np.asarray(lat, dtype=np.float32).view(np.uint32).astype(np.uint64)
    lon_bits = np.asarray(lon, dtype=np.float32).view(np.uint32).astype(np.uint64)
    return (lat_bits << np.uint64(32)) | lon_bits


def select_local_context_rows(
    rows: np.ndarray,
    k: int,
    mode: str,
    rng: np.random.Generator,
) -> np.ndarray:
    k = int(k)
    if rows.size <= k:
        return rows
    if mode == "nearest":
        return rows[:k]
    if mode == "farthest":
        return rows[-k:]
    if mode == "random":
        return rng.choice(rows, size=k, replace=False)
    raise ValueError(f"unknown local context selection mode {mode!r}")


def _stable_unit_interval(text: str, seed: int) -> float:
    digest = hashlib.blake2b(f"{seed}:{text}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="big", signed=False) / float(2**64)


def normalize_query_row_sampling(value: Any) -> str:
    """Validate how training query rows are ordered within each modality."""
    mode = "with_replacement" if value is None else str(value)
    if mode not in QUERY_ROW_SAMPLING_MODES:
        raise ValueError(
            "query_row_sampling must be one of "
            f"{list(QUERY_ROW_SAMPLING_MODES)}, got {mode!r}"
        )
    return mode


def _mix_uint64(values: np.ndarray | np.uint64) -> np.ndarray:
    """Vectorized SplitMix64 finalizer used to key compact permutations."""
    mixed = np.asarray(values, dtype=np.uint64).copy()
    with np.errstate(over="ignore"):
        mixed ^= mixed >> np.uint64(30)
        mixed *= np.uint64(0xBF58476D1CE4E5B9)
        mixed ^= mixed >> np.uint64(27)
        mixed *= np.uint64(0x94D049BB133111EB)
        mixed ^= mixed >> np.uint64(31)
    return mixed


def _feistel_permutation(
    values: np.ndarray,
    keys: np.ndarray,
    *,
    half_bits: int,
) -> np.ndarray:
    """Apply a keyed four-round permutation over an even-width bit domain."""
    half_mask = np.uint64((1 << half_bits) - 1)
    left = values >> np.uint64(half_bits)
    right = values & half_mask
    round_constant = np.uint64(0x9E3779B97F4A7C15)
    for round_index in range(4):
        with np.errstate(over="ignore"):
            round_keys = keys + np.uint64(round_index + 1) * round_constant
        function = _mix_uint64(right ^ round_keys) & half_mask
        left, right = right, (left ^ function) & half_mask
    return (left << np.uint64(half_bits)) | right


def shuffled_permutation_positions(
    occurrences: np.ndarray,
    size: int,
    *,
    seed: int,
    modality_id: int,
) -> np.ndarray:
    """Map stream occurrences to memory-free shuffled permutations of ``range(size)``.

    Each consecutive group of ``size`` occurrences is a complete keyed
    permutation. A new key is used for the next group, so query rows repeat only
    after every row in the preceding permutation has been selected. Cycle-walked
    Feistel permutations avoid materializing arrays as large as the source table.
    """
    if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size <= 0:
        raise ValueError("permutation size must be a positive integer")
    occurrence_array = np.asarray(occurrences, dtype=np.uint64)
    if occurrence_array.ndim != 1:
        raise ValueError("occurrences must be one-dimensional")
    if occurrence_array.size == 0 or size == 1:
        return np.zeros(occurrence_array.shape, dtype=np.int64)

    size_uint = np.uint64(size)
    cycles = occurrence_array // size_uint
    positions = occurrence_array % size_uint
    domain_bits = max(2, 2 * (((size - 1).bit_length() + 1) // 2))
    half_bits = domain_bits // 2
    seed_material = hashlib.blake2b(
        f"query-row:{int(seed)}:{int(modality_id)}".encode("utf-8"),
        digest_size=8,
    ).digest()
    base_key = np.uint64(int.from_bytes(seed_material, "little"))
    keys = _mix_uint64(cycles ^ base_key)

    result = positions.copy()
    pending = np.ones(result.shape, dtype=np.bool_)
    while bool(pending.any()):
        result[pending] = _feistel_permutation(
            result[pending],
            keys[pending],
            half_bits=half_bits,
        )
        pending = result >= size_uint
    return result.astype(np.int64, copy=False)


def _lat_lon_depth_to_ecef(lat_deg: np.ndarray, lon_deg: np.ndarray, depth_m: np.ndarray) -> np.ndarray:
    lat = np.deg2rad(lat_deg.astype(np.float64))
    lon = np.deg2rad(lon_deg.astype(np.float64))
    radius = EARTH_RADIUS_M - depth_m.astype(np.float64)
    x = radius * np.cos(lat) * np.cos(lon)
    y = radius * np.cos(lat) * np.sin(lon)
    z = radius * np.sin(lat)
    return np.stack([x, y, z], axis=1)


def _query_tree(tree: KDTree, ecef_points: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    distances, local = tree.query(ecef_points, k=k)
    distances = np.asarray(distances, dtype=np.float64)
    local = np.asarray(local)
    if distances.ndim == 1:
        distances = distances[:, None]
        local = local[:, None]
    return distances, local


def spatial_block_ids(
    lat: np.ndarray,
    lon: np.ndarray,
    block_size_degrees: float,
) -> np.ndarray:
    block_size = float(block_size_degrees)
    if not np.isfinite(block_size) or block_size <= 0.0:
        raise ValueError("block_size_degrees must be a positive finite number")
    block_lat = np.floor(lat.astype(np.float64) / block_size).astype(np.int64)
    block_lon = np.floor(lon.astype(np.float64) / block_size).astype(np.int64)
    return np.asarray([f"{lat}:{lon}" for lat, lon in zip(block_lat, block_lon)], dtype=object)


@dataclass(frozen=True)
class TestRectangle:
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float

    def contains(self, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        return (
            (lat >= self.lat_min)
            & (lat <= self.lat_max)
            & (lon >= self.lon_min)
            & (lon <= self.lon_max)
        )


def normalize_test_rectangle(raw: dict[str, float] | None) -> TestRectangle | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise TypeError("test_rectangle must be a mapping")
    required = ("lat_min", "lat_max", "lon_min", "lon_max")
    missing = [key for key in required if key not in raw]
    if missing:
        raise ValueError(f"test_rectangle missing keys: {missing}")
    rectangle = TestRectangle(
        lat_min=float(raw["lat_min"]),
        lat_max=float(raw["lat_max"]),
        lon_min=float(raw["lon_min"]),
        lon_max=float(raw["lon_max"]),
    )
    values = np.asarray(
        [rectangle.lat_min, rectangle.lat_max, rectangle.lon_min, rectangle.lon_max],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(values)):
        raise ValueError("test_rectangle bounds must be finite")
    if not -90.0 <= rectangle.lat_min <= rectangle.lat_max <= 90.0:
        raise ValueError("test_rectangle latitude bounds must satisfy -90 <= lat_min <= lat_max <= 90")
    if not -180.0 <= rectangle.lon_min <= rectangle.lon_max <= 180.0:
        raise ValueError("test_rectangle longitude bounds must satisfy -180 <= lon_min <= lon_max <= 180")
    return rectangle


def _assign_block_split(block_id: str, fractions: dict[str, float], seed: int) -> str:
    threshold = _stable_unit_interval(block_id, seed)
    train_fraction = float(fractions.get("train", 0.0))
    val_fraction = float(fractions.get("val", 0.0))
    if threshold < train_fraction:
        return "train"
    if threshold < train_fraction + val_fraction:
        return "val"
    return "test"


def _train_val_block_fractions(fractions: dict[str, float]) -> dict[str, float]:
    train_fraction = float(fractions.get("train", 0.0))
    val_fraction = float(fractions.get("val", 0.0))
    total = train_fraction + val_fraction
    if total <= 0.0:
        raise ValueError("test_rectangle requires positive train or val block split fraction")
    return {
        "train": train_fraction / total,
        "val": val_fraction / total,
        "test": 0.0,
    }


def assign_block_splits(
    lat: np.ndarray,
    lon: np.ndarray,
    *,
    block_split_fractions: dict[str, float],
    block_size_degrees: float,
    seed: int,
    test_rectangle: dict[str, float] | TestRectangle | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    lat = lat.astype(np.float64)
    lon = lon.astype(np.float64)
    block_ids = spatial_block_ids(lat, lon, block_size_degrees)
    rectangle = (
        test_rectangle
        if isinstance(test_rectangle, TestRectangle)
        else normalize_test_rectangle(test_rectangle)
    )
    split_fractions = (
        block_split_fractions
        if rectangle is None
        else _train_val_block_fractions(block_split_fractions)
    )
    block_split = {
        block_id: _assign_block_split(block_id, split_fractions, seed)
        for block_id in set(block_ids.tolist())
    }
    splits = np.asarray([block_split[block_id] for block_id in block_ids], dtype=object)
    if rectangle is not None:
        splits[rectangle.contains(lat, lon)] = "test"
    return block_ids, splits


def compact_block_splits(
    lat: np.ndarray,
    lon: np.ndarray,
    *,
    block_split_fractions: dict[str, float],
    block_size_degrees: float,
    seed: int,
    test_rectangle: dict[str, float] | TestRectangle | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assign the legacy block split while retaining only compact numeric IDs.

    The legacy public helper returns one Python string per row. That is convenient
    for small interactive datasets but costs several GiB for the large training
    catalog. Here strings are created only for unique cells so the exact existing
    hash/split behavior is preserved.
    """
    block_size = float(block_size_degrees)
    if not np.isfinite(block_size) or block_size <= 0.0:
        raise ValueError("block_size_degrees must be a positive finite number")
    block_lat = np.floor(np.asarray(lat, dtype=np.float64) / block_size)
    block_lon = np.floor(np.asarray(lon, dtype=np.float64) / block_size)
    int32 = np.iinfo(np.int32)
    if (
        block_lat.min(initial=0) < int32.min
        or block_lat.max(initial=0) > int32.max
        or block_lon.min(initial=0) < int32.min
        or block_lon.max(initial=0) > int32.max
    ):
        raise ValueError("spatial block coordinates exceed int32 range")

    cells = np.empty(block_lat.size, dtype=[("lat", "<i4"), ("lon", "<i4")])
    cells["lat"] = block_lat.astype(np.int32)
    cells["lon"] = block_lon.astype(np.int32)
    unique_cells, inverse = np.unique(cells, return_inverse=True)
    cell_coordinates = np.column_stack(
        [unique_cells["lat"], unique_cells["lon"]]
    ).astype(np.int32, copy=False)
    if unique_cells.size <= np.iinfo(np.uint16).max + 1:
        cell_ids = inverse.astype(np.uint16)
    elif unique_cells.size <= np.iinfo(np.uint32).max + 1:
        cell_ids = inverse.astype(np.uint32)
    else:
        cell_ids = inverse.astype(np.uint64)

    rectangle = (
        test_rectangle
        if isinstance(test_rectangle, TestRectangle)
        else normalize_test_rectangle(test_rectangle)
    )
    split_fractions = (
        block_split_fractions
        if rectangle is None
        else _train_val_block_fractions(block_split_fractions)
    )
    cell_split_codes = np.asarray(
        [
            BLOCK_SPLIT_TO_CODE[
                _assign_block_split(f"{int(cell_lat)}:{int(cell_lon)}", split_fractions, seed)
            ]
            for cell_lat, cell_lon in cell_coordinates
        ],
        dtype=np.uint8,
    )
    row_split_codes = cell_split_codes[cell_ids]
    if rectangle is not None:
        row_split_codes = row_split_codes.copy()
        row_split_codes[rectangle.contains(lat, lon)] = BLOCK_SPLIT_TO_CODE["test"]
    return cell_coordinates, cell_ids, cell_split_codes, row_split_codes


def group_kfold_indices(
    frame: pd.DataFrame,
    settings: dict[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Assign whole groups to deterministic K-fold validation/test splits.

    Group order follows first occurrence in the source table. When shuffling is
    enabled, the implementation intentionally matches sklearn's KFold ordering
    for the same number of groups and legacy RandomState seed.
    """
    columns = settings["columns"]
    group_keys = pd.MultiIndex.from_frame(frame[columns])
    group_ids, unique_groups = pd.factorize(group_keys, sort=False)
    n_groups = len(unique_groups)
    n_splits = int(settings["n_splits"])
    validation_fold = settings["validation_fold"]
    test_fold = settings["test_fold"]
    # A null/null group split is an explicit all-training refit. No fold is
    # selected, so requiring enough groups to populate every nominal fold is
    # unnecessary (and rejects legitimate single-provenance context layers).
    if n_groups < n_splits and (
        validation_fold is not None or test_fold is not None
    ):
        raise ValueError(
            f"group_split has {n_groups} groups but requests {n_splits} folds"
        )

    ordered_groups = np.arange(n_groups, dtype=np.int64)
    if settings["shuffle"]:
        np.random.RandomState(int(settings["seed"])).shuffle(ordered_groups)
    fold_sizes = np.full(n_splits, n_groups // n_splits, dtype=np.int64)
    fold_sizes[: n_groups % n_splits] += 1
    fold_by_group = np.empty(n_groups, dtype=np.int64)
    offset = 0
    for fold, fold_size in enumerate(fold_sizes):
        selected = ordered_groups[offset : offset + fold_size]
        fold_by_group[selected] = fold
        offset += int(fold_size)

    row_folds = fold_by_group[group_ids]
    val_mask = (
        np.zeros(len(frame), dtype=bool)
        if validation_fold is None
        else row_folds == int(validation_fold)
    )
    test_mask = (
        np.zeros(len(frame), dtype=bool)
        if test_fold is None
        else row_folds == int(test_fold)
    )
    indices = {
        "train": np.flatnonzero(~val_mask & ~test_mask).astype(np.int64),
        "val": np.flatnonzero(val_mask).astype(np.int64),
        "test": np.flatnonzero(test_mask).astype(np.int64),
    }
    summary = {
        "columns": list(columns),
        "n_groups": n_groups,
        "n_splits": n_splits,
        "validation_fold": validation_fold,
        "test_fold": test_fold,
        "group_counts": {
            "train": int(np.unique(group_ids[indices["train"]]).size),
            "val": int(np.unique(group_ids[indices["val"]]).size),
            "test": int(np.unique(group_ids[indices["test"]]).size),
        },
        "row_counts": {name: int(rows.size) for name, rows in indices.items()},
    }
    return indices, summary


@dataclass
class ModalitySpec:
    name: str
    path: str
    target_col: str
    target_kind: str
    lat_col: str = "lat"
    lon_col: str = "lon"
    depth_col: str = "depth_m"
    n_bins: int = 128
    bin_strategy: str = "quantile"
    bin_range: list[float] | None = None
    periodic_period: float | None = None
    loss_type: str = "CE"
    loss_mix: dict[str, float] | None = None
    loss_value_transform: str = "identity"
    target_encoding: str = "one_hot"
    context_encoding: str = "one_hot"
    loss_weight: float = 1.0
    query_weight: float = 1.0
    query_start_epoch: int = 0
    adaptive_query_sampling: bool = True
    max_rows: int | None = None
    task_vector: list[float] | None = None
    depth_fill: float | None = None
    target_modality_drop_prob: float | None = None
    validation_context_policy: str | None = None
    exclude_context_modalities: tuple[str, ...] = ()
    context_points: int | list[int] | tuple[int, ...] | None = None
    group_split: dict[str, Any] | None = None
    split_col: str | None = None
    test_rectangle: dict[str, float] | None = None

    def __post_init__(self) -> None:
        if self.test_rectangle is not None:
            normalize_test_rectangle(self.test_rectangle)
            if self.split_col is not None or self.group_split is not None:
                raise ValueError(
                    f"{self.name}: test_rectangle cannot be combined with split_col or group_split"
                )
        self.loss_type = str(self.loss_type).upper()
        self.loss_value_transform = str(self.loss_value_transform).lower()
        self.target_encoding = str(self.target_encoding).lower().replace("-", "_")
        self.context_encoding = str(self.context_encoding).lower().replace("-", "_")
        if self.split_col is not None and (
            not isinstance(self.split_col, str) or not self.split_col.strip()
        ):
            raise ValueError(f"{self.name}: split_col must be a non-empty string")
        if self.split_col is not None:
            self.split_col = self.split_col.strip()
        if self.split_col is not None and self.group_split is not None:
            raise ValueError(f"{self.name}: split_col and group_split are mutually exclusive")
        if not isinstance(self.adaptive_query_sampling, bool):
            raise ValueError(
                f"{self.name}: adaptive_query_sampling must be true or false"
            )
        if self.context_points is not None:
            self.context_points = normalize_point_count_setting(
                self.context_points,
                name=f"{self.name}.context_points",
                allow_zero=True,
            )
        if self.target_modality_drop_prob is not None:
            if (
                isinstance(self.target_modality_drop_prob, bool)
                or not isinstance(
                    self.target_modality_drop_prob,
                    (int, float, np.integer, np.floating),
                )
                or not np.isfinite(self.target_modality_drop_prob)
                or not 0.0 <= float(self.target_modality_drop_prob) <= 1.0
            ):
                raise ValueError(
                    f"{self.name}: target_modality_drop_prob must be between 0 and 1"
                )
            self.target_modality_drop_prob = float(
                self.target_modality_drop_prob
            )
        if (
            self.validation_context_policy is not None
            and self.validation_context_policy not in CONTEXT_POLICIES
        ):
            raise ValueError(
                f"{self.name}: validation_context_policy must be one of "
                f"{list(CONTEXT_POLICIES)}"
            )
        if not isinstance(self.exclude_context_modalities, (list, tuple)):
            raise ValueError(
                f"{self.name}: exclude_context_modalities must be a list of modality names"
            )
        if any(
            not isinstance(name, str) or not name
            for name in self.exclude_context_modalities
        ):
            raise ValueError(
                f"{self.name}: exclude_context_modalities must contain non-empty strings"
            )
        if len(self.exclude_context_modalities) != len(
            set(self.exclude_context_modalities)
        ):
            raise ValueError(
                f"{self.name}: exclude_context_modalities contains duplicate names"
            )
        self.exclude_context_modalities = tuple(self.exclude_context_modalities)
        if self.group_split is not None:
            if not isinstance(self.group_split, dict):
                raise ValueError(f"{self.name}: group_split must be a mapping")
            allowed = {
                "columns",
                "n_splits",
                "validation_fold",
                "test_fold",
                "shuffle",
                "seed",
            }
            unknown = sorted(set(self.group_split) - allowed)
            if unknown:
                raise ValueError(
                    f"{self.name}: group_split has unknown settings {unknown}"
                )
            columns = self.group_split.get("columns")
            if (
                not isinstance(columns, list)
                or not columns
                or any(not isinstance(column, str) or not column for column in columns)
            ):
                raise ValueError(
                    f"{self.name}: group_split.columns must be a non-empty list of column names"
                )
            n_splits = self.group_split.get("n_splits")
            if (
                isinstance(n_splits, bool)
                or not isinstance(n_splits, (int, np.integer))
                or int(n_splits) < 2
            ):
                raise ValueError(
                    f"{self.name}: group_split.n_splits must be an integer of at least 2"
                )
            n_splits = int(n_splits)
            validation_fold = self.group_split.get("validation_fold")
            if validation_fold is not None and (
                isinstance(validation_fold, bool)
                or not isinstance(validation_fold, (int, np.integer))
                or not 0 <= int(validation_fold) < n_splits
            ):
                raise ValueError(
                    f"{self.name}: group_split.validation_fold must be null or between 0 and "
                    f"{n_splits - 1}"
                )
            test_fold = self.group_split.get("test_fold")
            if test_fold is not None and (
                isinstance(test_fold, bool)
                or not isinstance(test_fold, (int, np.integer))
                or not 0 <= int(test_fold) < n_splits
            ):
                raise ValueError(
                    f"{self.name}: group_split.test_fold must be null or between 0 and "
                    f"{n_splits - 1}"
                )
            if (
                validation_fold is not None
                and test_fold is not None
                and int(test_fold) == int(validation_fold)
            ):
                raise ValueError(
                    f"{self.name}: group_split validation_fold and test_fold must differ"
                )
            shuffle = self.group_split.get("shuffle", True)
            if not isinstance(shuffle, bool):
                raise ValueError(f"{self.name}: group_split.shuffle must be boolean")
            split_seed = self.group_split.get("seed", 0)
            if isinstance(split_seed, bool) or not isinstance(
                split_seed, (int, np.integer)
            ):
                raise ValueError(f"{self.name}: group_split.seed must be an integer")
            self.group_split = {
                "columns": list(dict.fromkeys(columns)),
                "n_splits": n_splits,
                "validation_fold": (
                    None if validation_fold is None else int(validation_fold)
                ),
                "test_fold": None if test_fold is None else int(test_fold),
                "shuffle": shuffle,
                "seed": int(split_seed),
            }
        if isinstance(self.query_start_epoch, bool) or not isinstance(
            self.query_start_epoch, (int, np.integer)
        ):
            raise ValueError(f"{self.name}: query_start_epoch must be a non-negative integer")
        self.query_start_epoch = int(self.query_start_epoch)
        if self.query_start_epoch < 0:
            raise ValueError(f"{self.name}: query_start_epoch must be a non-negative integer")
        if self.loss_type not in {"CE", "MAE", "MSE"}:
            raise ValueError(f"{self.name}: loss_type must be one of CE, MAE, or MSE")
        if self.loss_value_transform not in {"identity", "pow10"}:
            raise ValueError(
                f"{self.name}: loss_value_transform must be identity or pow10"
            )
        if (
            self.loss_value_transform != "identity"
            and self.target_kind != "continuous"
        ):
            raise ValueError(
                f"{self.name}: loss_value_transform requires a continuous target"
            )
        if (
            self.loss_value_transform != "identity"
            and self.periodic_period is not None
        ):
            raise ValueError(
                f"{self.name}: loss_value_transform does not support periodic targets"
            )
        if self.loss_mix is not None:
            if not isinstance(self.loss_mix, dict) or not self.loss_mix:
                raise ValueError(f"{self.name}: loss_mix must be a non-empty mapping")
            normalized_mix: dict[str, float] = {}
            for raw_component, raw_weight in self.loss_mix.items():
                component = str(raw_component).upper()
                if component not in {"CE", "MAE", "MSE"}:
                    raise ValueError(
                        f"{self.name}: loss_mix components must be CE, MAE, or MSE"
                    )
                if (
                    isinstance(raw_weight, bool)
                    or not isinstance(raw_weight, (int, float, np.integer, np.floating))
                    or not np.isfinite(raw_weight)
                    or float(raw_weight) < 0.0
                ):
                    raise ValueError(
                        f"{self.name}: loss_mix weights must be finite and non-negative"
                    )
                normalized_mix[component] = float(raw_weight)
            normalized_mix = {
                component: normalized_mix.get(component, 0.0)
                for component in ("CE", "MAE", "MSE")
            }
            if not np.isclose(sum(normalized_mix.values()), 1.0, atol=1e-8):
                raise ValueError(f"{self.name}: loss_mix weights must sum to 1")
            if self.loss_type != "CE":
                raise ValueError(f"{self.name}: loss_mix requires loss_type=CE")
            if self.target_kind != "continuous":
                raise ValueError(
                    f"{self.name}: loss_mix requires a continuous target"
                )
            if self.periodic_period is not None and (
                normalized_mix["MAE"] > 0.0 or normalized_mix["MSE"] > 0.0
            ):
                raise ValueError(
                    f"{self.name}: MAE/MSE loss_mix components do not support periodic targets"
                )
            self.loss_mix = normalized_mix
        if self.target_encoding not in {"one_hot", "two_hot"}:
            raise ValueError(
                f"{self.name}: target_encoding must be one_hot or two_hot"
            )
        if self.context_encoding not in {"one_hot", "two_hot"}:
            raise ValueError(
                f"{self.name}: context_encoding must be one_hot or two_hot"
            )
        if self.target_kind != "continuous" and self.loss_type != "CE":
            raise ValueError(f"{self.name}: loss_type={self.loss_type} is only supported for continuous targets")
        if self.target_encoding == "two_hot" and (
            self.target_kind != "continuous" or self.loss_type != "CE"
        ):
            raise ValueError(
                f"{self.name}: target_encoding=two_hot requires a continuous target with CE loss"
            )
        if self.context_encoding == "two_hot" and self.target_kind != "continuous":
            raise ValueError(
                f"{self.name}: context_encoding=two_hot requires a continuous target"
            )


def encode_context_values(
    table: "ModalityTable",
    rows: np.ndarray,
    *,
    uses_two_hot_context: bool,
) -> np.ndarray:
    """Encode context values using the representation expected by the model."""
    if table.spec.context_encoding == "two_hot":
        values = table.codec.encode_two_hot(
            table.values[rows],
            periodic_period=getattr(table.spec, "periodic_period", None),
        )
    else:
        values = table.class_ids[rows].astype(np.int64, copy=False)
    if uses_two_hot_context:
        values = values.astype(np.float32, copy=False)
    return values


def query_modality_probabilities(
    query_modality_ids: list[int],
    tables: list[ModalityTable],
    *,
    row_count_alpha: float = 0.0,
    row_count_split_kind: str = "block",
) -> np.ndarray:
    if not np.isfinite(row_count_alpha) or row_count_alpha < 0.0:
        raise ValueError("query_weight_alpha must be finite and non-negative")
    weights = np.asarray(
        [float(tables[idx].spec.query_weight) for idx in query_modality_ids],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(weights)):
        raise ValueError("query_weight must be finite")
    if np.any(weights < 0.0):
        raise ValueError("query_weight must be non-negative")
    if row_count_alpha:
        train_counts = np.asarray(
            [
                tables[idx].rows_for_split("train", row_count_split_kind).size
                for idx in query_modality_ids
            ],
            dtype=np.float64,
        )
        weights *= np.power(train_counts, row_count_alpha)
    total = float(weights.sum())
    if total <= 0.0:
        raise ValueError("at least one enabled query modality must have positive query_weight")
    return weights / total


def robust_iqr_scale(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 1.0
    q25, q75 = np.percentile(values, [25.0, 75.0])
    scale = float(q75 - q25)
    if np.isfinite(scale) and scale > 0.0:
        return scale
    scale = float(values.std())
    if np.isfinite(scale) and scale > 0.0:
        return scale
    return 1.0


def normalize_depth_normalization_clip(value: Any) -> float | None:
    """Validate an optional symmetric clip for standardized depth features."""
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not np.isfinite(value)
        or float(value) <= 0.0
    ):
        raise ValueError("depth_normalization_clip must be a positive finite number")
    return float(value)


def standardized_depth(
    depth: np.ndarray,
    mean: float,
    std: float,
    clip: float | None = None,
) -> np.ndarray:
    """Standardize depth and optionally clip its outlier leverage symmetrically."""
    normalized = (np.asarray(depth) - float(mean)) / float(std)
    if clip is not None:
        normalized = np.clip(normalized, -clip, clip)
    return normalized


class CategoricalValuesView:
    """Array-like, reversible categorical values backed by compact class IDs."""

    def __init__(self, class_ids: np.ndarray, categories: tuple[str, ...]):
        self.class_ids = class_ids
        self.categories = categories

    def __len__(self) -> int:
        return len(self.class_ids)

    def __getitem__(self, key: Any) -> Any:
        categories = np.asarray(self.categories, dtype=object)
        return categories[self.class_ids[key]]

    def __array__(
        self,
        dtype: np.dtype[Any] | None = None,
        copy: bool | None = None,
    ) -> np.ndarray:
        values = np.asarray(self.categories, dtype=object)[self.class_ids]
        if dtype is not None:
            values = values.astype(dtype, copy=False)
        if copy:
            values = values.copy()
        return values


def select_query_row_metadata(
    table: "ModalityTable",
    query_row: int,
    target_id: int,
    resources: dict[str, Any],
) -> tuple[np.integer, np.ndarray]:
    """Select recorded query metadata or the modality-only fallback."""
    if resources.get("query_mode", "static_fallback") == "recorded":
        if table.row_text_ids is None or table.row_numeric_metadata is None:
            raise ValueError("query metadata was requested but the table has no row metadata")
        numeric_width = int(resources["numeric_field_ids"].shape[1])
        numeric = np.full(numeric_width, np.nan, dtype=np.float32)
        recorded = table.row_numeric_metadata[query_row]
        numeric[: recorded.shape[0]] = recorded
        return table.row_text_ids[query_row], numeric
    return (
        resources["fallback_ids"][target_id],
        np.full(resources["numeric_field_ids"].shape[1], np.nan, dtype=np.float32),
    )


class ModalityTable:
    def __init__(
        self,
        spec: ModalitySpec,
        train_fraction: float,
        block_split_fractions: dict[str, float],
        block_size_degrees: float,
        seed: int,
        block_seed: int,
        test_rectangle: dict[str, float] | None = None,
        diagnostics: bool = True,
        row_metadata_fields: list[dict[str, str]] | None = None,
        row_metadata_lookup: dict[str, int] | None = None,
        row_metadata_missing_value: str = "not provided",
        row_metadata_numeric_width: int = 0,
        depth_normalization_clip: float | None = None,
    ):
        self.spec = spec
        self.name = spec.name
        self.diagnostics = diagnostics
        self.depth_normalization_clip = normalize_depth_normalization_clip(
            depth_normalization_clip
        )
        # A modality-specific holdout overrides the optional dataset-wide box.
        if spec.test_rectangle is not None:
            test_rectangle = spec.test_rectangle
        self.test_rectangle = (
            test_rectangle
            if isinstance(test_rectangle, TestRectangle)
            else normalize_test_rectangle(test_rectangle)
        )

        group_cols = [] if spec.group_split is None else spec.group_split["columns"]
        split_cols = [] if spec.split_col is None else [spec.split_col]
        required_cols = [
            spec.lat_col,
            spec.lon_col,
            spec.depth_col,
            spec.target_col,
            *group_cols,
            *split_cols,
        ]
        self.row_metadata_fields = list(row_metadata_fields or [])
        self.row_metadata_categorical_fields = [
            field for field in self.row_metadata_fields if field["type"] == "categorical"
        ]
        self.row_metadata_numeric_fields = [
            field for field in self.row_metadata_fields if field["type"] == "numeric"
        ]
        metadata_cols = [field["column"] for field in self.row_metadata_fields]
        cols = list(dict.fromkeys([*required_cols, *metadata_cols]))
        with _Timer(f"{spec.name}: read parquet columns={cols} path={spec.path}", diagnostics):
            try:
                df = pd.read_parquet(spec.path, columns=cols)
            except Exception as exc:
                raise ValueError(f"{spec.name}: failed to read required columns {cols} from {spec.path}") from exc
        raw_rows = len(df)

        with _Timer(f"{spec.name}: filter rows raw_rows={raw_rows}", diagnostics):
            if spec.depth_fill is not None:
                df[spec.depth_col] = df[spec.depth_col].fillna(spec.depth_fill)
            df = df.dropna(subset=required_cols).reset_index(drop=True)
            finite_mask = (
                np.isfinite(df[spec.lat_col].to_numpy(np.float64))
                & np.isfinite(df[spec.lon_col].to_numpy(np.float64))
                & np.isfinite(df[spec.depth_col].to_numpy(np.float64))
            )
            finite_mask &= df[spec.lat_col].to_numpy(np.float64) >= -90.0
            finite_mask &= df[spec.lat_col].to_numpy(np.float64) <= 90.0
            finite_mask &= df[spec.lon_col].to_numpy(np.float64) >= -180.0
            finite_mask &= df[spec.lon_col].to_numpy(np.float64) <= 180.0
            if spec.target_kind == "continuous":
                finite_mask &= np.isfinite(df[spec.target_col].to_numpy(np.float64))
            if not finite_mask.all():
                df = df.loc[finite_mask].reset_index(drop=True)
            if spec.max_rows is not None and len(df) > spec.max_rows:
                df = df.sample(n=spec.max_rows, random_state=seed).reset_index(drop=True)
            if len(df) < 2:
                raise ValueError(f"{spec.name}: need at least two rows after filtering")
        if diagnostics:
            print(f"[data] {spec.name}: rows raw={raw_rows} filtered={len(df)}", flush=True)

        if spec.split_col is not None:
            with _Timer(
                f"{spec.name}: predefined split rows={len(df)} column={spec.split_col}",
                diagnostics,
            ):
                categorical_splits = pd.Categorical(df[spec.split_col])
                normalized_categories = [
                    "val"
                    if str(value).strip().lower() == "validation"
                    else str(value).strip().lower()
                    for value in categorical_splits.categories
                ]
                unknown = sorted(set(normalized_categories) - set(BLOCK_SPLIT_NAMES))
                if unknown:
                    raise ValueError(
                        f"{spec.name}: {spec.split_col} contains unknown split labels {unknown}; "
                        "expected train, val/validation, or test"
                    )
                category_codes = np.asarray(
                    [BLOCK_SPLIT_TO_CODE[name] for name in normalized_categories],
                    dtype=np.uint8,
                )
                row_split_codes = category_codes[categorical_splits.codes]
                predefined_indices = {
                    name: np.flatnonzero(
                        row_split_codes == BLOCK_SPLIT_TO_CODE[name]
                    ).astype(np.int64)
                    for name in BLOCK_SPLIT_NAMES
                }
                if predefined_indices["train"].size == 0:
                    raise ValueError(f"{spec.name}: predefined split has no train rows")
                self.random_indices_by_split = predefined_indices
                self.block_indices_by_split = predefined_indices
                self.train_indices = predefined_indices["train"]
                self.val_indices = predefined_indices["val"]
                self.test_indices = predefined_indices["test"]
                self.block_cells = np.empty((0, 2), dtype=np.int32)
                self.block_cell_ids = np.empty(0, dtype=np.uint16)
                self.block_split_codes_by_cell = np.empty(0, dtype=np.uint8)
        else:
            with _Timer(f"{spec.name}: random split rows={len(df)}", diagnostics):
                rng = np.random.default_rng(seed)
                order = rng.permutation(len(df))
                split = max(1, min(len(df) - 1, int(len(df) * train_fraction)))
                self.random_indices_by_split = {
                    "train": order[:split],
                    "val": order[split:],
                    "test": np.asarray([], dtype=np.int64),
                }

            with _Timer(
                f"{spec.name}: block split rows={len(df)} block_size_degrees={block_size_degrees}",
                diagnostics,
            ):
                (
                    self.block_cells,
                    self.block_cell_ids,
                    self.block_split_codes_by_cell,
                    block_split_codes,
                ) = compact_block_splits(
                    df[spec.lat_col].to_numpy(np.float64),
                    df[spec.lon_col].to_numpy(np.float64),
                    block_split_fractions=block_split_fractions,
                    block_size_degrees=block_size_degrees,
                    seed=block_seed,
                    test_rectangle=self.test_rectangle,
                )
                self.block_indices_by_split = {
                    name: np.flatnonzero(block_split_codes == BLOCK_SPLIT_TO_CODE[name]).astype(
                        np.int64
                    )
                    for name in BLOCK_SPLIT_NAMES
                }
                self.train_indices = self.block_indices_by_split["train"]
                self.val_indices = self.block_indices_by_split["val"]
                self.test_indices = self.block_indices_by_split["test"]
                self._ensure_nonempty_block_train(block_split_codes)
        self.group_split_summary: dict[str, Any] | None = None
        if spec.group_split is not None:
            with _Timer(
                f"{spec.name}: group K-fold split columns={spec.group_split['columns']}",
                diagnostics,
            ):
                group_indices, self.group_split_summary = group_kfold_indices(
                    df, spec.group_split
                )
                self.block_indices_by_split = group_indices
                self.train_indices = group_indices["train"]
                self.val_indices = group_indices["val"]
                self.test_indices = group_indices["test"]
        if diagnostics:
            strategy = (
                "predefined"
                if spec.split_col is not None
                else "group_kfold"
                if spec.group_split is not None
                else "spatial_block"
            )
            group_details = ""
            if self.group_split_summary is not None:
                counts = self.group_split_summary["group_counts"]
                group_details = (
                    " groups="
                    f"{counts['train']}/{counts['val']}/{counts['test']}"
                    f" folds=val:{self.group_split_summary['validation_fold']}"
                    f",test:{self.group_split_summary['test_fold']}"
                )
            print(
                f"[data] {spec.name}: {strategy} rows "
                f"train={self.train_indices.size} val={self.val_indices.size} "
                f"test={self.test_indices.size}{group_details}",
                flush=True,
            )

        with _Timer(
            f"{spec.name}: fit codec kind={spec.target_kind} strategy={spec.bin_strategy} bins={spec.n_bins}",
            diagnostics,
        ):
            if spec.target_kind == "continuous":
                train_values = df.loc[self.train_indices, spec.target_col].to_numpy()
                loss_scale_values = np.asarray(train_values, dtype=np.float64)
                if spec.loss_value_transform == "pow10":
                    with np.errstate(over="ignore", invalid="ignore"):
                        loss_scale_values = np.power(10.0, loss_scale_values)
                    if np.any(
                        np.isfinite(train_values) & ~np.isfinite(loss_scale_values)
                    ):
                        raise ValueError(
                            f"{spec.name}: pow10 loss_value_transform overflowed "
                            "finite training targets"
                        )
                self.continuous_loss_scale = robust_iqr_scale(loss_scale_values)
                self.codec = ContinuousBinCodec.from_values(
                    spec.name,
                    train_values.astype(np.float32),
                    n_bins=spec.n_bins,
                    strategy=spec.bin_strategy,
                    bin_range=tuple(spec.bin_range) if spec.bin_range is not None else None,
                )
            elif spec.target_kind == "categorical":
                self.continuous_loss_scale = 1.0
                self.codec = CategoricalCodec.from_values(spec.name, df[spec.target_col].to_numpy())
            else:
                raise ValueError(f"{spec.name}: unsupported target_kind {spec.target_kind!r}")

        with _Timer(f"{spec.name}: materialize arrays and encode rows={len(df)}", diagnostics):
            self.lat = df[spec.lat_col].to_numpy(np.float32)
            self.lon = df[spec.lon_col].to_numpy(np.float32)
            self.depth = df[spec.depth_col].to_numpy(np.float32)
            raw_values = df[spec.target_col].to_numpy()
            self.class_ids = self.codec.encode(raw_values)
            self._values: np.ndarray | None = (
                np.asarray(raw_values) if spec.target_kind == "continuous" else None
            )
            self.row_text_ids: np.ndarray | None = None
            if row_metadata_lookup is not None:
                if self.row_metadata_categorical_fields:
                    normalized = []
                    for field in self.row_metadata_categorical_fields:
                        normalized.append(
                            df[field["column"]].map(
                                lambda value: normalize_row_metadata_value(
                                    value, row_metadata_missing_value
                                )
                            )
                        )
                    keys = normalized[0]
                    for values in normalized[1:]:
                        keys = keys.str.cat(values, sep="\x1f")
                    mapped = keys.map(row_metadata_lookup)
                    if mapped.isna().any():
                        missing_keys = sorted(set(keys[mapped.isna()].tolist()))[:5]
                        raise ValueError(
                            f"{spec.name}: row-metadata cache is missing keys {missing_keys}"
                        )
                    self.row_text_ids = mapped.to_numpy(np.int64)
                else:
                    fallback = row_metadata_lookup.get(ROW_METADATA_FALLBACK_KEY)
                    if fallback is None:
                        raise ValueError(f"{spec.name}: row-metadata fallback is missing")
                    self.row_text_ids = np.full(len(df), fallback, dtype=np.int64)

            self.row_numeric_metadata: np.ndarray | None = None
            self.row_numeric_normalization: dict[str, tuple[float, float]] = {}
            if row_metadata_lookup is not None:
                numeric_columns = []
                for field in self.row_metadata_numeric_fields:
                    values = pd.to_numeric(df[field["column"]], errors="coerce").to_numpy(
                        np.float64
                    )
                    train_values = values[self.train_indices]
                    finite_train = train_values[np.isfinite(train_values)]
                    center = float(np.median(finite_train)) if finite_train.size else 0.0
                    scale = robust_iqr_scale(finite_train)
                    self.row_numeric_normalization[field["column"]] = (center, scale)
                    normalized_values = (values - center) / scale
                    normalized_values = np.clip(normalized_values, -8.0, 8.0)
                    numeric_columns.append(normalized_values.astype(np.float32))
                self.row_numeric_metadata = (
                    np.column_stack(numeric_columns).astype(np.float32, copy=False)
                    if numeric_columns
                    else np.empty((len(df), 0), dtype=np.float32)
                )
                if self.row_numeric_metadata.shape[1] > row_metadata_numeric_width:
                    raise ValueError(
                        f"{spec.name}: numeric row metadata exceeds configured width"
                    )

        with _Timer(f"{spec.name}: build base features rows={len(df)}", diagnostics):
            train_depth = self.depth[self.train_indices]
            self.depth_mean = float(train_depth.mean())
            self.depth_std = float(train_depth.std() + 1e-6)

            depth_norm = standardized_depth(
                self.depth,
                self.depth_mean,
                self.depth_std,
                self.depth_normalization_clip,
            )
            self.base_features = np.column_stack(
                [
                    depth_norm,
                    np.deg2rad(self.lat),
                    np.deg2rad(self.lon),
                ]
            ).astype(np.float32)

        with _Timer(f"{spec.name}: convert to ECEF rows={len(df)}", diagnostics):
            self.ecef = _lat_lon_depth_to_ecef(self.lat, self.lon, self.depth)
        self._tree_cache: dict[tuple[int, ...], KDTree] = {}
        self._combined_rows_cache: dict[tuple[str, tuple[str, ...]], np.ndarray] = {}

    @property
    def values(self) -> np.ndarray | CategoricalValuesView:
        if self._values is not None:
            return self._values
        assert isinstance(self.codec, CategoricalCodec)
        return CategoricalValuesView(self.class_ids, self.codec.categories)

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        # Trees contain rank-local native indexes. Rebuild them from mmap-backed
        # coordinates after loading rather than serializing opaque native state.
        state["_tree_cache"] = {}
        state["_combined_rows_cache"] = {}
        return state

    @staticmethod
    def _tree_key(candidate_rows: np.ndarray) -> tuple[int, int]:
        data_ptr = int(candidate_rows.__array_interface__["data"][0])
        return (data_ptr, int(candidate_rows.size))

    def prebuild_tree(self, candidate_rows: np.ndarray) -> None:
        if candidate_rows.size == 0:
            return
        key = self._tree_key(candidate_rows)
        if key not in self._tree_cache:
            with _Timer(
                f"{self.name}: prebuild KDTree candidate_rows={candidate_rows.size}",
                self.diagnostics,
            ):
                self._tree_cache[key] = KDTree(self.ecef[candidate_rows])

    def _ensure_nonempty_block_train(self, block_split_codes: np.ndarray) -> None:
        if self.train_indices.size > 0:
            return
        if self.test_rectangle is not None:
            raise ValueError(f"{self.name}: test_rectangle leaves no block train rows")
        # Extremely small modalities can miss the train bucket by block hash.
        # Move the first random-train row into the block-train split so codecs
        # and training context remain well-defined.
        fallback = int(self.random_indices_by_split["train"][0])
        block_split_codes[fallback] = BLOCK_SPLIT_TO_CODE["train"]
        for name in BLOCK_SPLIT_NAMES:
            self.block_indices_by_split[name] = np.flatnonzero(
                block_split_codes == BLOCK_SPLIT_TO_CODE[name]
            ).astype(np.int64)
        self.train_indices = self.block_indices_by_split["train"]
        self.val_indices = self.block_indices_by_split["val"]
        self.test_indices = self.block_indices_by_split["test"]

    def rows_for_split(self, split: str, split_kind: str) -> np.ndarray:
        if split_kind == "block":
            return self.block_indices_by_split[split]
        if split_kind == "random":
            return self.random_indices_by_split[split]
        raise ValueError(f"unknown split_kind {split_kind!r}")

    def rows_for_splits(self, splits: list[str], split_kind: str) -> np.ndarray:
        key = (split_kind, tuple(splits))
        cached = self._combined_rows_cache.get(key)
        if cached is not None:
            return cached
        parts = [self.rows_for_split(split, split_kind) for split in splits]
        parts = [part for part in parts if part.size > 0]
        if not parts:
            rows = np.asarray([], dtype=np.int64)
        elif len(parts) == 1:
            rows = parts[0]
        else:
            rows = np.concatenate(parts).astype(np.int64, copy=False)
        self._combined_rows_cache[key] = rows
        return rows

    def feature_at(self, row_idx: int, task_vector: np.ndarray) -> np.ndarray:
        return np.concatenate([self.base_features[row_idx], task_vector]).astype(np.float32)

    def nearest_train_rows(self, row_idx: int, k: int, exclude_self: bool) -> np.ndarray:
        return self.nearest_rows_to_point(
            self.ecef[row_idx : row_idx + 1],
            candidate_rows=self.train_indices,
            k=k,
            exclude_row=row_idx if exclude_self else None,
        )

    def nearest_train_rows_to_point(self, ecef_point: np.ndarray, k: int, exclude_row: int | None = None) -> np.ndarray:
        return self.nearest_rows_to_point(ecef_point, candidate_rows=self.train_indices, k=k, exclude_row=exclude_row)

    def nearest_rows_to_point(
        self,
        ecef_point: np.ndarray,
        candidate_rows: np.ndarray,
        k: int,
        exclude_row: int | None = None,
    ) -> np.ndarray:
        rows = self.nearest_rows_to_points(
            ecef_point,
            candidate_rows=candidate_rows,
            k=k,
            exclude_rows=(
                np.asarray([exclude_row], dtype=np.int64)
                if exclude_row is not None
                else None
            ),
        )
        return rows[0] if rows else np.asarray([], dtype=np.int64)

    def local_context_rows_to_point(
        self,
        ecef_point: np.ndarray,
        candidate_rows: np.ndarray,
        k: int,
        pool_multiplier: int,
        selection_mode: str,
        rng: np.random.Generator,
        exclude_row: int | None = None,
    ) -> np.ndarray:
        k = int(k)
        pool_multiplier = int(pool_multiplier)
        if k <= 0 or candidate_rows.size == 0:
            return candidate_rows[:0]
        pool_size = max(k, k * pool_multiplier)
        rows = self.nearest_rows_to_points(
            ecef_point,
            candidate_rows=candidate_rows,
            k=pool_size,
            exclude_rows=(
                np.asarray([exclude_row], dtype=np.int64)
                if exclude_row is not None
                else None
            ),
        )
        pool_rows = rows[0] if rows else np.asarray([], dtype=np.int64)
        return select_local_context_rows(pool_rows, k, selection_mode, rng)

    def query_rows_to_points(
        self,
        ecef_points: np.ndarray,
        candidate_rows: np.ndarray,
        k: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        if ecef_points.ndim != 2:
            raise ValueError("ecef_points must have shape (n_points, 3)")
        if candidate_rows.size == 0:
            shape = (ecef_points.shape[0], 0)
            return (
                np.empty(shape, dtype=np.float64),
                np.empty(shape, dtype=np.int64),
            )
        k = min(int(k), candidate_rows.size)
        if k <= 0:
            shape = (ecef_points.shape[0], 0)
            return (
                np.empty(shape, dtype=np.float64),
                np.empty(shape, dtype=np.int64),
            )
        key = self._tree_key(candidate_rows)
        tree = self._tree_cache.get(key)
        if tree is None:
            with _Timer(
                f"{self.name}: lazy KDTree build candidate_rows={candidate_rows.size}",
                self.diagnostics,
            ):
                tree = KDTree(self.ecef[candidate_rows])
            self._tree_cache[key] = tree
        distances, local = _query_tree(tree, ecef_points, k=k)
        return distances, candidate_rows[local]

    def nearest_rows_to_points(
        self,
        ecef_points: np.ndarray,
        candidate_rows: np.ndarray,
        k: int,
        exclude_rows: np.ndarray | None = None,
    ) -> list[np.ndarray]:
        if ecef_points.ndim != 2:
            raise ValueError("ecef_points must have shape (n_points, 3)")
        if exclude_rows is not None and exclude_rows.shape[0] != ecef_points.shape[0]:
            raise ValueError("exclude_rows must align with ecef_points")
        if candidate_rows.size == 0:
            empty = np.asarray([], dtype=np.int64)
            return [empty for _ in range(ecef_points.shape[0])]
        k = int(k)
        if k <= 0:
            empty = np.asarray([], dtype=np.int64)
            return [empty for _ in range(ecef_points.shape[0])]
        k_query = min(len(candidate_rows), k + 1 if exclude_rows is not None else k)
        _distances, queried_rows = self.query_rows_to_points(
            ecef_points,
            candidate_rows=candidate_rows,
            k=k_query,
        )
        result = []
        for idx, rows in enumerate(queried_rows):
            if exclude_rows is not None:
                rows = rows[rows != int(exclude_rows[idx])]
            result.append(rows[:k])
        return result

    def random_rows(
        self,
        rng: np.random.Generator,
        candidate_rows: np.ndarray,
        k: int,
        exclude_row: int | None = None,
    ) -> np.ndarray:
        k = int(k)
        if candidate_rows.size == 0 or k <= 0:
            return candidate_rows[:0]
        if exclude_row is None:
            replace = candidate_rows.size < k
            return rng.choice(candidate_rows, size=k, replace=replace)

        if candidate_rows.size == 1:
            return (
                candidate_rows[:0]
                if int(candidate_rows[0]) == int(exclude_row)
                else np.full(k, int(candidate_rows[0]), dtype=candidate_rows.dtype)
            )

        replace = candidate_rows.size - 1 < k
        if not replace:
            draw_count = min(candidate_rows.size, k + 1)
            candidate_positions = rng.choice(
                candidate_rows.size,
                size=draw_count,
                replace=False,
            )
            drawn = candidate_rows[candidate_positions]
            drawn = drawn[drawn != int(exclude_row)]
            return drawn[:k]

        selected = np.empty(k, dtype=candidate_rows.dtype)
        filled = 0
        while filled < k:
            remaining = k - filled
            candidate_positions = rng.choice(
                candidate_rows.size,
                size=remaining,
                replace=True,
            )
            drawn = candidate_rows[candidate_positions]
            drawn = drawn[drawn != int(exclude_row)]
            if drawn.size == 0:
                continue
            take = min(remaining, drawn.size)
            selected[filled : filled + take] = drawn[:take]
            filled += take
        return selected

    def random_train_rows(self, rng: np.random.Generator, k: int, exclude_row: int | None = None) -> np.ndarray:
        return self.random_rows(rng, self.train_indices, k, exclude_row=exclude_row)


class MultimodalDataset(Dataset):
    def __init__(
        self,
        modality_specs: list[dict[str, Any]],
        split: str,
        samples_per_epoch: int,
        context_points: int | None = None,
        context_points_per_modality: int | list[int] | None = None,
        target_context_points: int | list[int] | None = None,
        train_fraction: float = 0.9,
        split_kind: str = "block",
        query_split_kind: str | None = None,
        context_split_kind: str | None = None,
        context_splits: list[str] | None = None,
        context_policy: str = "full",
        query_modalities: list[str] | None = None,
        block_split_fractions: dict[str, float] | None = None,
        block_size_degrees: float = 1.0,
        test_rectangle: dict[str, float] | None = None,
        modality_drop_prob: float = 0.25,
        target_modality_drop_prob: float | None = None,
        random_global_context_prob: float = 0.0,
        random_global_exclude_query_location: bool = False,
        h3_context_config: dict[str, Any] | None = None,
        h3_context_index: Any | None = None,
        local_context_pool_multiplier: int | list[int] | tuple[int, ...] = 1,
        local_context_selection_probs: dict[str, float] | None = None,
        target_local_context_selection_probs: dict[str, float] | None = None,
        seed: int = 0,
        split_seed: int | None = None,
        preloaded_tables: list[ModalityTable] | None = None,
        diagnostics: bool = True,
        dataloader_diagnostics_every: int = 0,
        query_weight_alpha: float = 0.0,
        row_metadata_resources: dict[str, Any] | None = None,
        prebuild_context_trees: bool = True,
        depth_normalization_clip: float | None = None,
        return_training_provenance: bool = False,
        query_row_sampling: str = "with_replacement",
        target_context_groups: dict[str, Any] | None = None,
        use_validation_context_policies: bool = False,
        spatial_index_backend: str = BACKEND_IN_PROCESS,
        always_global_context: bool = False,
    ):
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be 'train', 'val', or 'test'")
        if split_kind not in {"block", "random"}:
            raise ValueError("split_kind must be 'block' or 'random'")
        if context_policy not in CONTEXT_POLICIES:
            raise ValueError("context_policy must be 'full', 'no_target', or 'target_only'")
        if (context_points is None) == (context_points_per_modality is None):
            raise ValueError(
                "define exactly one of context_points or context_points_per_modality"
            )
        context_points_per_modality_setting = normalize_point_count_setting(
            context_points_per_modality,
            name="context_points_per_modality",
            allow_zero=True,
        )
        target_context_points_setting = normalize_point_count_setting(
            target_context_points,
            name="target_context_points",
            allow_zero=True,
        )
        if context_points is not None and context_points <= 0:
            raise ValueError("context_points must be positive")
        if not 0.0 <= modality_drop_prob <= 1.0:
            raise ValueError("modality_drop_prob must be between 0 and 1")
        if target_modality_drop_prob is None:
            target_modality_drop_prob = modality_drop_prob
        if not 0.0 <= target_modality_drop_prob <= 1.0:
            raise ValueError("target_modality_drop_prob must be between 0 and 1")
        if not 0.0 <= random_global_context_prob <= 1.0:
            raise ValueError("random_global_context_prob must be between 0 and 1")
        from h3_context import normalize_h3_context_config

        self.h3_context_config = normalize_h3_context_config(h3_context_config)
        if (
            self.h3_context_config is not None
            and random_global_context_prob
            + self.h3_context_config["modality_probability"]
            > 1.0
        ):
            raise ValueError(
                "random_global_context_prob and data.h3_context.modality_probability "
                "must sum to at most 1"
            )
        if self.h3_context_config is not None and h3_context_index is None:
            raise ValueError("an H3 context index is required when data.h3_context is enabled")
        if self.h3_context_config is None and h3_context_index is not None:
            raise ValueError("an H3 context index was provided without data.h3_context")
        self.h3_context_index = h3_context_index
        self.local_context_pool_multiplier = normalize_positive_int_setting(
            local_context_pool_multiplier,
            name="local_context_pool_multiplier",
        )
        self.local_context_selection_probs = normalize_local_context_selection_probs(
            local_context_selection_probs
        )
        self.target_local_context_selection_probs = normalize_target_local_context_selection_probs(
            self.local_context_selection_probs,
            target_local_context_selection_probs,
        )
        self._local_context_selection_modes = list(LOCAL_CONTEXT_SELECTION_MODES)
        self._local_context_selection_probabilities = np.asarray(
            [
                self.local_context_selection_probs[mode]
                for mode in self._local_context_selection_modes
            ],
            dtype=np.float64,
        )
        self._target_local_context_selection_probabilities = np.asarray(
            [
                self.target_local_context_selection_probs[mode]
                for mode in self._local_context_selection_modes
            ],
            dtype=np.float64,
        )
        self.split = split
        self.query_split_kind = query_split_kind or split_kind
        self.context_split_kind = context_split_kind or split_kind
        if self.query_split_kind not in {"block", "random"} or self.context_split_kind not in {"block", "random"}:
            raise ValueError("query/context split kinds must be 'block' or 'random'")
        self.context_splits = list(context_splits or (["train"] if split == "train" else ["train", split]))
        for context_split in self.context_splits:
            if context_split not in {"train", "val", "test"}:
                raise ValueError(f"unknown context split {context_split!r}")
        self.context_policy = context_policy
        if spatial_index_backend not in {BACKEND_IN_PROCESS, BACKEND_NODE_LOCAL}:
            raise ValueError(f"unsupported spatial-index backend {spatial_index_backend!r}")
        self.spatial_index_backend = spatial_index_backend
        self._spatial_index_client = (
            NodeLocalSpatialIndexClient.from_environment()
            if spatial_index_backend == BACKEND_NODE_LOCAL
            else None
        )
        self._spatial_context_index_key = context_index_key(
            self.context_split_kind, self.context_splits
        )
        self.use_validation_context_policies = bool(
            use_validation_context_policies
        )
        self.context_points_per_modality = context_points_per_modality_setting
        self.target_context_points = target_context_points_setting
        self.samples_per_epoch = samples_per_epoch
        self.modality_drop_prob = modality_drop_prob
        self.target_modality_drop_prob = target_modality_drop_prob
        self.random_global_context_prob = random_global_context_prob if split == "train" else 0.0
        self.always_global_context = always_global_context
        self._global_pools = {}
        if always_global_context:
            if self.h3_context_config is not None:
                raise ValueError("always_global_context is incompatible with H3 context")
            self.random_global_context_prob = 1.0
        self.h3_modality_context_prob = (
            self.h3_context_config["modality_probability"]
            if split == "train" and self.h3_context_config is not None
            else 0.0
        )
        self.random_global_exclude_query_location = bool(
            random_global_exclude_query_location
        )
        self.diagnostics = diagnostics
        self.dataloader_diagnostics_every = int(dataloader_diagnostics_every)
        if self.dataloader_diagnostics_every < 0:
            raise ValueError("dataloader_diagnostics_every must be non-negative")
        self._dataloader_diagnostic_state: dict[str, Any] | None = None
        self.seed = seed + (0 if split == "train" else 10_000)
        self._epoch = mp.Value("q", 0)
        resolved_split_seed = seed if split_seed is None else split_seed
        split_fractions = dict(block_split_fractions or {})
        if not split_fractions:
            heldout_fraction = max(0.0, 1.0 - float(train_fraction))
            split_fractions = {
                "train": float(train_fraction),
                "val": heldout_fraction / 2.0,
                "test": heldout_fraction / 2.0,
            }
        total_fraction = sum(float(split_fractions.get(name, 0.0)) for name in ("train", "val", "test"))
        if total_fraction <= 0.0:
            raise ValueError("block_split_fractions must contain a positive total")
        self.block_split_fractions = {
            name: float(split_fractions.get(name, 0.0)) / total_fraction
            for name in ("train", "val", "test")
        }
        self.block_size_degrees = float(block_size_degrees)
        if not np.isfinite(self.block_size_degrees) or self.block_size_degrees <= 0.0:
            raise ValueError("block_size_degrees must be a positive finite number")
        self.test_rectangle = normalize_test_rectangle(test_rectangle)
        self._context_rows_cache: dict[int, np.ndarray] = {}
        self._context_row_count_cache: dict[int, int] = {}
        self.depth_normalization_clip = normalize_depth_normalization_clip(
            depth_normalization_clip
        )
        self.return_training_provenance = bool(return_training_provenance)
        self.query_row_sampling = normalize_query_row_sampling(query_row_sampling)
        if self.query_row_sampling != "with_replacement" and self.split != "train":
            raise ValueError(
                "shuffled query-row sampling is supported only for training datasets"
            )
        self._batched_getitems_enabled = True
        self.row_metadata_resources = row_metadata_resources
        if row_metadata_resources is not None and row_metadata_resources.get(
            "query_mode", "static_fallback"
        ) not in {"static_fallback", "recorded"}:
            raise ValueError("row metadata query mode must be 'static_fallback' or 'recorded'")

        specs = [ModalitySpec(**raw) for raw in modality_specs]
        context_points_by_modality = {
            modality_id: spec.context_points
            for modality_id, spec in enumerate(specs)
            if spec.context_points is not None
        }
        if context_points is None:
            assert context_points_per_modality_setting is not None
            per_modality_max = max_point_count(context_points_per_modality_setting)
            assert per_modality_max is not None
            per_modality_maxima = [
                int(
                    max_point_count(
                        context_points_by_modality.get(
                            modality_id, context_points_per_modality_setting
                        )
                    )
                )
                for modality_id in range(len(specs))
            ]
            target_context_max = max_point_count(target_context_points_setting)
            if target_context_max is None:
                context_points = sum(per_modality_maxima)
            else:
                eligible_target_ids = [
                    modality_id
                    for modality_id, spec in enumerate(specs)
                    if float(spec.query_weight) > 0.0
                ]
                context_points = max(
                    sum(per_modality_maxima)
                    - per_modality_maxima[target_id]
                    + target_context_max
                    for target_id in eligible_target_ids
                )
        target_context_max = max_point_count(target_context_points_setting)
        if target_context_max is not None and not 0 <= target_context_max <= context_points:
            raise ValueError("target_context_points must be between 0 and context_points")
        self.context_points = context_points
        self.context_points_by_modality = context_points_by_modality
        if preloaded_tables is None:
            with _Timer(
                f"dataset split={split}: build modality tables count={len(specs)}",
                diagnostics,
            ):
                row_catalog = (
                    row_metadata_resources["catalog"]
                    if row_metadata_resources is not None
                    else None
                )
                self.tables = [
                    ModalityTable(
                        spec,
                        train_fraction=train_fraction,
                        block_split_fractions=self.block_split_fractions,
                        block_size_degrees=self.block_size_degrees,
                        seed=resolved_split_seed + i,
                        block_seed=resolved_split_seed,
                        test_rectangle=self.test_rectangle,
                        diagnostics=diagnostics,
                        row_metadata_fields=(
                            row_catalog["modalities"][spec.name]
                            if row_catalog is not None
                            else None
                        ),
                        row_metadata_lookup=(
                            row_metadata_resources["lookup"][spec.name]
                            if row_metadata_resources is not None
                            else None
                        ),
                        row_metadata_missing_value=(
                            row_catalog["missing_value"]
                            if row_catalog is not None
                            else "not provided"
                        ),
                        row_metadata_numeric_width=(
                            int(row_metadata_resources["numeric_field_ids"].shape[1])
                            if row_metadata_resources is not None
                            else 0
                        ),
                        depth_normalization_clip=self.depth_normalization_clip,
                    )
                    for i, spec in enumerate(specs)
                ]
        else:
            if [table.spec for table in preloaded_tables] != specs:
                raise ValueError("preloaded tables do not match modality_specs")
            self.tables = list(preloaded_tables)
            if row_metadata_resources is not None and any(
                table.row_text_ids is None for table in self.tables
            ):
                raise ValueError("preloaded tables lack configured row metadata")
        self.modality_names = [table.name for table in self.tables]
        self.name_to_id = {name: idx for idx, name in enumerate(self.modality_names)}
        self._target_modality_drop_probs = np.asarray(
            [
                (
                    self.target_modality_drop_prob
                    if getattr(
                        table.spec, "target_modality_drop_prob", None
                    )
                    is None
                    else table.spec.target_modality_drop_prob
                )
                for table in self.tables
            ],
            dtype=np.float64,
        )
        self._validation_context_policies = tuple(
            (
                self.context_policy
                if getattr(table.spec, "validation_context_policy", None)
                is None
                else table.spec.validation_context_policy
            )
            for table in self.tables
        )
        effective_context_policies = tuple(
            self._validation_context_policies[target_id]
            if self.use_validation_context_policies
            else self.context_policy
            for target_id in range(len(self.tables))
        )
        self._allowed_context_modality_ids = resolve_allowed_context_modality_ids(
            self.modality_names,
            [
                tuple(getattr(table.spec, "exclude_context_modalities", ()))
                for table in self.tables
            ],
            effective_context_policies,
        )
        self.target_context_groups = normalize_target_context_groups(
            target_context_groups, self.modality_names
        )
        self._target_context_group_keys: dict[int, np.ndarray] = {}
        self._target_context_group_count_cache: dict[
            int, tuple[np.ndarray, np.ndarray]
        ] = {}
        for name, settings in self.target_context_groups.items():
            modality_id = self.name_to_id[name]
            table = self.tables[modality_id]
            if settings["kind"] == "exact_lat_lon":
                self._target_context_group_keys[modality_id] = (
                    exact_lat_lon_group_keys(table.lat, table.lon)
                )
        self.max_classes = max(table.codec.num_classes for table in self.tables)
        self.uses_two_hot_context = any(
            table.spec.context_encoding == "two_hot" for table in self.tables
        )
        if query_modalities is None:
            allowed_query_ids = set(range(len(self.tables)))
        else:
            unknown = sorted(set(query_modalities) - set(self.name_to_id))
            if unknown:
                raise ValueError(f"unknown query modalities: {unknown}")
            allowed_query_ids = {self.name_to_id[name] for name in query_modalities}
        self.query_modality_ids = [
            idx
            for idx, table in enumerate(self.tables)
            if idx in allowed_query_ids and table.rows_for_split(self.split, self.query_split_kind).size > 0
        ]
        if not self.query_modality_ids:
            raise ValueError(f"no modalities have {self.query_split_kind} {self.split} query rows")
        self._query_schedule_epochs: list[int] = []
        self._query_modality_ids_by_schedule: list[list[int]] = []
        self._query_modality_probs_by_schedule: list[np.ndarray] = []
        schedule_epochs = (
            sorted(
                {
                    int(self.tables[idx].spec.query_start_epoch)
                    for idx in self.query_modality_ids
                }
                | {0}
            )
            if self.split == "train"
            else [0]
        )
        for schedule_epoch in schedule_epochs:
            active_ids = [
                idx
                for idx in self.query_modality_ids
                if self.split != "train"
                or int(self.tables[idx].spec.query_start_epoch) <= schedule_epoch
            ]
            if not active_ids:
                if schedule_epoch == 0:
                    raise ValueError(
                        "at least one training query modality must have "
                        "query_start_epoch=0"
                    )
                continue
            try:
                probabilities = query_modality_probabilities(
                    active_ids,
                    self.tables,
                    row_count_alpha=query_weight_alpha,
                    row_count_split_kind=self.query_split_kind,
                )
            except ValueError as error:
                if schedule_epoch == 0 and "positive query_weight" in str(error):
                    raise ValueError(
                        "at least one positive-weight training query modality must "
                        "have query_start_epoch=0"
                    ) from error
                raise
            self._query_schedule_epochs.append(schedule_epoch)
            self._query_modality_ids_by_schedule.append(active_ids)
            self._query_modality_probs_by_schedule.append(probabilities)
        self._query_sampling_multipliers = mp.RawArray(
            "d", np.ones(len(self.tables), dtype=np.float64)
        )
        self._query_sampling_version = mp.Value("q", 0, lock=False)
        self._cached_query_sampling_version = -1
        self._cached_query_sampling_epoch = -1
        self._cached_query_modality_ids: list[int] = []
        self._cached_query_modality_probs = np.asarray([], dtype=np.float64)
        self.query_modality_probs = self._query_modality_probs_by_schedule[0]
        self._has_delayed_query_modalities = len(self._query_schedule_epochs) > 1

        self._query_row_occurrence_counts = np.zeros(
            len(self.tables), dtype=np.uint64
        )
        self._query_row_schedule_epoch = mp.Value("q", -1, lock=False)
        self._query_row_schedule_size = mp.Value("q", 0, lock=False)
        self._query_row_schedule_target_ids: Any | None = None
        self._query_row_schedule_rows: Any | None = None
        if self.query_row_sampling == "shuffled_without_replacement":
            self._query_row_schedule_target_ids = mp.RawArray(
                "i", self.samples_per_epoch
            )
            self._query_row_schedule_rows = mp.RawArray(
                "q", self.samples_per_epoch
            )

        for idx, table in enumerate(self.tables):
            if table.spec.task_vector is None:
                vec = np.zeros(len(self.tables), dtype=np.float32)
                vec[idx] = 1.0
            else:
                vec = np.asarray(table.spec.task_vector, dtype=np.float32)
            table.task_vector = vec
        self._identity_task_vectors = all(
            table.task_vector.shape == (len(self.tables),)
            and np.count_nonzero(table.task_vector) == 1
            and table.task_vector[idx] == 1.0
            for idx, table in enumerate(self.tables)
        )
        if prebuild_context_trees and not always_global_context and self._spatial_index_client is None:
            with _Timer(
                f"dataset split={split}: prebuild context trees context_splits={self.context_splits} policy={self.context_policy}",
                diagnostics,
            ):
                self._prebuild_context_trees()

    @property
    def n_features(self) -> int:
        return 3 + len(self.tables[0].task_vector)

    @property
    def head_sizes(self) -> dict[str, int]:
        return {table.name: table.codec.num_classes for table in self.tables}

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _query_rows(self, table: ModalityTable) -> np.ndarray:
        rows = table.rows_for_split(self.split, self.query_split_kind)
        if rows.size == 0:
            raise ValueError(f"{table.name}: no {self.query_split_kind} {self.split} query rows")
        return rows

    def _context_rows(self, table: ModalityTable) -> np.ndarray:
        table_id = self.name_to_id[table.name]
        cached = self._context_rows_cache.get(table_id)
        if cached is not None:
            return cached
        rows = table.rows_for_splits(self.context_splits, self.context_split_kind)
        self._context_rows_cache[table_id] = rows
        return rows

    def global_row_pool(self, table, splits):
        key = (table.name, tuple(splits))
        if key not in self._global_pools:
            self._global_pools[key] = GlobalRowPool(
                table.rows_for_split(split, self.context_split_kind) for split in splits
            )
        return self._global_pools[key]

    def _sample_global_rows(self, table, rng, k, exclude_row, target_table, query_row):
        if self.always_global_context:
            pool = self.global_row_pool(table, self.context_splits)
            if self.random_global_exclude_query_location:
                return self._random_rows_excluding_query_location(
                    table, rng, pool, k, query_lat=float(target_table.lat[query_row]),
                    query_lon=float(target_table.lon[query_row]), exclude_row=exclude_row,
                )
            if exclude_row is None:
                return pool.sample(rng, k, replace=pool.size < k)
            if pool.size > k:
                rows = pool.sample(rng, k + 1)
                return rows[rows != exclude_row][:k]
            # The entire pool fits in a single context. Preserve replacement
            # and query-row exclusion semantics for these small modalities.
            candidates = pool.take(np.arange(pool.size))
        else:
            candidates = self._context_rows(table)
            if self.random_global_exclude_query_location:
                return self._random_rows_excluding_query_location(
                    table, rng, candidates, k, query_lat=float(target_table.lat[query_row]),
                    query_lon=float(target_table.lon[query_row]), exclude_row=exclude_row,
                )
        return table.random_rows(rng, candidates, k, exclude_row)

    def _context_row_count(self, table: ModalityTable) -> int:
        """Count context candidates without concatenating their row indexes."""
        table_id = self.name_to_id[table.name]
        cached = self._context_row_count_cache.get(table_id)
        if cached is not None:
            return cached
        count = sum(
            int(table.rows_for_split(split, self.context_split_kind).size)
            for split in self.context_splits
        )
        self._context_row_count_cache[table_id] = count
        return count

    def _prebuild_context_trees(self) -> None:
        for table in self.tables:
            table.prebuild_tree(self._context_rows(table))

    def _query_context_rows_to_points(
        self,
        modality_id: int,
        ecef_points: np.ndarray,
        k: int,
    ) -> np.ndarray:
        """Query the configured context candidates through either exact backend."""
        table = self.tables[modality_id]
        if self._spatial_index_client is None:
            context_rows = self._context_rows(table)
            _distances, rows = table.query_rows_to_points(
                ecef_points,
                candidate_rows=context_rows,
                k=k,
            )
            return rows
        [(_distances, rows)] = self._spatial_index_client.query_many(
            [
                (
                    table.name,
                    self._spatial_context_index_key,
                    ecef_points,
                    k,
                )
            ],
            include_distances=False,
        )
        return rows

    def _query_context_rows_many(
        self,
        modality_id: int,
        requests: list[tuple[np.ndarray, int]],
    ) -> list[np.ndarray]:
        """Run every k-group for one modality in a single service round trip."""
        if not requests:
            return []
        table = self.tables[modality_id]
        if self._spatial_index_client is None:
            context_rows = self._context_rows(table)
            return [
                table.query_rows_to_points(
                    points, candidate_rows=context_rows, k=k
                )[1]
                for points, k in requests
            ]
        results = self._spatial_index_client.query_many(
            [
                (table.name, self._spatial_context_index_key, points, k)
                for points, k in requests
            ],
            include_distances=False,
        )
        return [rows for _distances, rows in results]

    def _target_context_group_counts(
        self, modality_id: int
    ) -> tuple[np.ndarray, np.ndarray]:
        cached = self._target_context_group_count_cache.get(modality_id)
        if cached is not None:
            return cached
        keys = self._target_context_group_keys[modality_id]
        context_rows = self._context_rows(self.tables[modality_id])
        unique, counts = np.unique(keys[context_rows], return_counts=True)
        cached = (unique, counts.astype(np.int64, copy=False))
        self._target_context_group_count_cache[modality_id] = cached
        return cached

    def _target_context_group_count(
        self, modality_id: int, group_key: np.uint64
    ) -> int:
        unique, counts = self._target_context_group_counts(modality_id)
        position = int(np.searchsorted(unique, group_key))
        if position >= unique.size or unique[position] != group_key:
            return 0
        return int(counts[position])

    def _target_context_group_key(
        self, modality_id: int, query_row: int
    ) -> np.uint64 | None:
        # A few diagnostic/test fixtures construct a minimal dataset via
        # ``__new__``. Treat the optional feature as disabled when its cache is
        # absent, matching the off-by-default runtime semantics.
        keys = getattr(self, "_target_context_group_keys", {}).get(modality_id)
        return None if keys is None else keys[query_row]

    def target_context_group_keys_for_coordinates(
        self,
        modality_id: int,
        latitudes: np.ndarray,
        longitudes: np.ndarray,
    ) -> np.ndarray | None:
        settings = self.target_context_groups.get(
            self.modality_names[modality_id]
        )
        if settings is None:
            return None
        if settings["kind"] == "exact_lat_lon":
            return exact_lat_lon_group_keys(latitudes, longitudes)
        raise RuntimeError(f"unsupported target context group settings: {settings}")

    def nearest_rows_excluding_target_groups(
        self,
        *,
        modality_id: int,
        ecef_points: np.ndarray,
        candidate_rows: np.ndarray,
        point_limit: int,
        query_group_keys: np.ndarray,
    ) -> list[np.ndarray]:
        """Batch exact nearest-neighbor queries with one forbidden group each."""
        table = self.tables[modality_id]
        group_counts = np.asarray(
            [
                self._target_context_group_count(modality_id, group_key)
                for group_key in query_group_keys
            ],
            dtype=np.int64,
        )
        query_ks = np.minimum(candidate_rows.size, point_limit + group_counts)
        result: list[np.ndarray | None] = [None] * len(ecef_points)
        for query_k in np.unique(query_ks):
            positions = np.flatnonzero(query_ks == query_k)
            queried = self._query_context_rows_to_points(
                modality_id, ecef_points[positions], int(query_k)
            )
            for position, rows in zip(positions, queried, strict=True):
                result[int(position)] = self._filter_target_context_group(
                    modality_id,
                    rows,
                    query_group_keys[position],
                )[:point_limit]
        return [
            rows if rows is not None else candidate_rows[:0]
            for rows in result
        ]

    def _filter_target_context_group(
        self,
        modality_id: int,
        rows: np.ndarray,
        query_group_key: np.uint64 | None,
    ) -> np.ndarray:
        if query_group_key is None:
            return rows
        keys = self._target_context_group_keys[modality_id]
        return rows[keys[rows] != query_group_key]

    def _local_target_context_rows_to_point(
        self,
        *,
        modality_id: int,
        table: ModalityTable,
        query_ecef: np.ndarray,
        context_row_count: int,
        point_limit: int,
        requested_k: int,
        selection_mode: str | None,
        rng: np.random.Generator,
        query_group_key: np.uint64,
    ) -> np.ndarray:
        """Select exact nearest context after excluding the query target group."""
        group_count = self._target_context_group_count(
            modality_id, query_group_key
        )
        query_k = min(context_row_count, requested_k + group_count)
        queried = self._query_context_rows_to_points(
            modality_id, query_ecef, query_k
        )
        rows = (
            queried[0]
            if len(queried)
            else np.empty(0, dtype=np.int64)
        )
        rows = self._filter_target_context_group(
            modality_id, rows, query_group_key
        )[:requested_k]
        if selection_mode is not None:
            rows = select_local_context_rows(
                rows, point_limit, selection_mode, rng
            )
        else:
            rows = rows[:point_limit]
        return rows

    def set_epoch(self, epoch: int, scheduled_samples: int | None = None) -> None:
        if isinstance(epoch, bool) or int(epoch) != epoch or epoch < 0:
            raise ValueError("epoch must be a non-negative integer")
        if scheduled_samples is None:
            scheduled_samples = self.samples_per_epoch
        if (
            isinstance(scheduled_samples, bool)
            or not isinstance(scheduled_samples, (int, np.integer))
            or not 0 < int(scheduled_samples) <= self.samples_per_epoch
        ):
            raise ValueError(
                "scheduled_samples must be between 1 and samples_per_epoch"
            )
        if self.query_row_sampling == "shuffled_without_replacement":
            self._prepare_query_row_schedule(epoch, int(scheduled_samples))
        self._epoch.value = int(epoch)

    def _prepare_query_row_schedule(
        self, epoch: int, scheduled_samples: int
    ) -> None:
        """Prepare one globally indexed target/query schedule for an epoch."""
        prepared_epoch = self._query_row_schedule_epoch.value
        prepared_size = self._query_row_schedule_size.value
        if prepared_epoch == epoch:
            if prepared_size != scheduled_samples:
                raise ValueError(
                    "query-row schedule was already prepared with a different "
                    "sample count"
                )
            return
        if prepared_epoch > epoch:
            raise ValueError("query-row schedule epochs must increase monotonically")

        active_ids, probabilities = self.query_sampling_for_epoch(epoch)
        schedule_rng = np.random.default_rng(
            np.random.SeedSequence([self.seed, int(epoch), 0x51524F57])
        )
        target_ids = np.asarray(
            schedule_rng.choice(
                active_ids,
                size=scheduled_samples,
                replace=True,
                p=probabilities,
            ),
            dtype=np.int32,
        )
        rows = np.empty(scheduled_samples, dtype=np.int64)
        for modality_id in active_ids:
            schedule_positions = np.flatnonzero(target_ids == modality_id)
            if schedule_positions.size == 0:
                continue
            table = self.tables[modality_id]
            query_candidates = self._query_rows(table)
            start = self._query_row_occurrence_counts[modality_id]
            occurrences = start + np.arange(
                schedule_positions.size, dtype=np.uint64
            )
            permutation_positions = shuffled_permutation_positions(
                occurrences,
                query_candidates.size,
                seed=self.seed,
                modality_id=modality_id,
            )
            rows[schedule_positions] = query_candidates[permutation_positions]
            self._query_row_occurrence_counts[modality_id] += np.uint64(
                schedule_positions.size
            )

        assert self._query_row_schedule_target_ids is not None
        assert self._query_row_schedule_rows is not None
        shared_target_ids = np.frombuffer(
            self._query_row_schedule_target_ids, dtype=np.int32
        )
        shared_rows = np.frombuffer(self._query_row_schedule_rows, dtype=np.int64)
        shared_target_ids[:scheduled_samples] = target_ids
        shared_rows[:scheduled_samples] = rows
        self._query_row_schedule_size.value = scheduled_samples
        # Publish the epoch only after both shared arrays are complete.
        self._query_row_schedule_epoch.value = epoch

    def query_row_sampling_state_dict(self) -> dict[str, Any]:
        """Return the small persistent state needed for exact continuation."""
        return {
            "mode": self.query_row_sampling,
            "modality_names": list(self.modality_names),
            "occurrence_counts": self._query_row_occurrence_counts.tolist(),
        }

    def load_query_row_sampling_state_dict(self, state: dict[str, Any]) -> None:
        """Restore per-modality stream positions from a training checkpoint."""
        if not isinstance(state, dict):
            raise ValueError("query-row sampling checkpoint state must be a mapping")
        if state.get("mode") != self.query_row_sampling:
            raise ValueError("query-row sampling checkpoint mode does not match config")
        if state.get("modality_names") != self.modality_names:
            raise ValueError(
                "query-row sampling checkpoint modalities do not match config"
            )
        counts = np.asarray(state.get("occurrence_counts"), dtype=np.uint64)
        if counts.shape != (len(self.tables),):
            raise ValueError(
                "query-row sampling checkpoint must have one count per modality"
            )
        self._query_row_occurrence_counts[:] = counts
        self._query_row_schedule_epoch.value = -1
        self._query_row_schedule_size.value = 0

    @staticmethod
    def _split_sample_index(index: Any) -> tuple[int, int]:
        if isinstance(index, tuple):
            if len(index) != 2:
                raise ValueError("positioned sample indices must contain two values")
            return int(index[0]), int(index[1])
        resolved = int(index)
        return resolved, resolved

    def _select_query(
        self,
        schedule_position: int,
        rng: np.random.Generator,
    ) -> tuple[int, "ModalityTable", int]:
        if self.query_row_sampling == "with_replacement":
            query_modality_ids, query_modality_probs = self.query_sampling_for_epoch()
            target_id = int(rng.choice(query_modality_ids, p=query_modality_probs))
            target_table = self.tables[target_id]
            query_row = int(rng.choice(self._query_rows(target_table)))
            return target_id, target_table, query_row

        if self._query_row_schedule_epoch.value != self._epoch.value:
            raise RuntimeError("query-row schedule was not prepared for this epoch")
        if not 0 <= schedule_position < self._query_row_schedule_size.value:
            raise IndexError(
                f"query-row schedule position {schedule_position} is out of range"
            )
        assert self._query_row_schedule_target_ids is not None
        assert self._query_row_schedule_rows is not None
        target_ids = np.frombuffer(
            self._query_row_schedule_target_ids, dtype=np.int32
        )
        query_rows = np.frombuffer(self._query_row_schedule_rows, dtype=np.int64)
        target_id = int(target_ids[schedule_position])
        target_table = self.tables[target_id]
        return target_id, target_table, int(query_rows[schedule_position])

    def query_sampling_multipliers(self) -> np.ndarray:
        """Return the training-only multipliers shared with DataLoader workers."""
        return np.frombuffer(
            self._query_sampling_multipliers, dtype=np.float64
        ).copy()

    def set_query_sampling_multipliers(
        self, multipliers: np.ndarray | list[float] | tuple[float, ...]
    ) -> None:
        """Update per-modality query multipliers for subsequent sampled items."""
        values = np.asarray(multipliers, dtype=np.float64)
        if values.shape != (len(self.tables),):
            raise ValueError(
                "query sampling multipliers must have one value per modality"
            )
        if not np.all(np.isfinite(values)) or np.any(values < 0.0):
            raise ValueError(
                "query sampling multipliers must be finite and non-negative"
            )
        active_ids, base_probabilities = self._base_query_sampling_for_epoch(
            self._epoch.value
        )
        if float(
            np.dot(base_probabilities, values[np.asarray(active_ids)])
        ) <= 0.0:
            raise ValueError(
                "at least one active query modality must have a positive "
                "sampling multiplier"
            )
        shared = np.frombuffer(
            self._query_sampling_multipliers, dtype=np.float64
        )
        shared[:] = values
        self._query_sampling_version.value += 1

    def _base_query_sampling_for_epoch(
        self, epoch: int
    ) -> tuple[list[int], np.ndarray]:
        schedule_index = bisect.bisect_right(
            self._query_schedule_epochs, epoch
        ) - 1
        if schedule_index < 0:
            raise RuntimeError(f"no query modalities are active at epoch {epoch}")
        return (
            self._query_modality_ids_by_schedule[schedule_index],
            self._query_modality_probs_by_schedule[schedule_index],
        )

    def query_sampling_for_epoch(
        self, epoch: int | None = None
    ) -> tuple[list[int], np.ndarray]:
        """Return query IDs and normalized probabilities active at an epoch."""
        resolved_epoch = self._epoch.value if epoch is None else int(epoch)
        version = self._query_sampling_version.value
        if (
            epoch is None
            and self._cached_query_sampling_version == version
            and self._cached_query_sampling_epoch == resolved_epoch
        ):
            return (
                self._cached_query_modality_ids,
                self._cached_query_modality_probs,
            )
        active_ids, base_probabilities = self._base_query_sampling_for_epoch(
            resolved_epoch
        )
        multipliers = np.frombuffer(
            self._query_sampling_multipliers, dtype=np.float64
        )[np.asarray(active_ids)]
        probabilities = base_probabilities * multipliers
        total = float(probabilities.sum())
        if total <= 0.0:
            raise RuntimeError(
                f"no positive query sampling weight at epoch {resolved_epoch}"
            )
        probabilities = probabilities / total
        if epoch is None:
            self._cached_query_sampling_version = version
            self._cached_query_sampling_epoch = resolved_epoch
            self._cached_query_modality_ids = active_ids
            self._cached_query_modality_probs = probabilities
        return active_ids, probabilities

    def active_query_modality_ids(self) -> list[int]:
        return self.query_sampling_for_epoch()[0]

    def _rng_for_item(
        self,
        idx: int,
        *,
        worker_seed: int | None = None,
        epoch: int | None = None,
    ) -> np.random.Generator:
        resolved_worker_seed = (
            torch.initial_seed() % (2**32)
            if worker_seed is None
            else int(worker_seed)
        )
        resolved_epoch = self._epoch.value if epoch is None else int(epoch)
        seed = np.random.SeedSequence(
            [self.seed, resolved_worker_seed, resolved_epoch, idx]
        )
        return np.random.default_rng(seed)

    def _choose_context_modalities(self, target_id: int, rng: np.random.Generator) -> list[int]:
        context_policy = (
            self._validation_context_policies[target_id]
            if getattr(self, "use_validation_context_policies", False)
            else self.context_policy
        )
        configured_allowed = getattr(self, "_allowed_context_modality_ids", None)
        if configured_allowed is None:
            eligible = list(range(len(self.tables)))
            if context_policy == "no_target":
                eligible.remove(target_id)
            elif context_policy == "target_only":
                eligible = [target_id]
        else:
            eligible = list(configured_allowed[target_id])
        if context_policy != "full":
            return eligible
        target_drop_prob = (
            getattr(
                self,
                "_target_modality_drop_probs",
                [self.target_modality_drop_prob] * len(self.tables),
            )[target_id]
            if self.split == "train"
            else self.target_modality_drop_prob
        )
        draws = rng.random(len(self.tables))
        kept = [
            idx
            for idx in eligible
            if draws[idx]
            >= (
                target_drop_prob
                if idx == target_id
                else self.modality_drop_prob
            )
        ]
        if not kept:
            if target_id in eligible:
                kept = [target_id]
            else:
                kept = [eligible[int(rng.integers(len(eligible)))]]
        return kept

    def _sample_local_context_selection_mode(
        self,
        *,
        target: bool,
        rng: np.random.Generator,
    ) -> str:
        probabilities = (
            self._target_local_context_selection_probabilities
            if target
            else self._local_context_selection_probabilities
        )
        draw = rng.random()
        if draw < probabilities[0]:
            return self._local_context_selection_modes[0]
        if draw < probabilities[0] + probabilities[1]:
            return self._local_context_selection_modes[1]
        return self._local_context_selection_modes[2]

    def _sample_modality_context_path(
        self, rng: np.random.Generator
    ) -> str:
        draw = rng.random()
        if draw < self.random_global_context_prob:
            return "random_global"
        if draw < (
            self.random_global_context_prob
            + getattr(self, "h3_modality_context_prob", 0.0)
        ):
            return "h3"
        return "local"

    def _sample_h3_context_parameters(
        self,
        target_table: "ModalityTable",
        query_row: int,
        rng: np.random.Generator,
    ) -> tuple[tuple[int, tuple[int, ...]], ...] | None:
        config = getattr(self, "h3_context_config", None)
        if config is None or self.split != "train":
            return None
        if rng.random() >= config["example_probability"]:
            return None
        return self._sample_h3_parameters(target_table, query_row, rng)

    def _sample_h3_parameters(
        self,
        target_table: "ModalityTable",
        query_row: int,
        rng: np.random.Generator,
    ) -> tuple[tuple[int, tuple[int, ...]], ...]:
        config = self.h3_context_config
        assert config is not None
        resolution = int(
            rng.choice(
                config["starting_resolutions"],
                p=config["starting_resolution_probabilities"],
            )
        )
        ring_distance = int(
            rng.choice(
                config["ring_distances"],
                p=config["ring_distance_probabilities"],
            )
        )
        assert self.h3_context_index is not None
        return self.h3_context_index.rings_for_query(
            float(target_table.lat[query_row]),
            float(target_table.lon[query_row]),
            resolution,
            config["minimum_resolution"],
            ring_distance,
        )

    @staticmethod
    def _random_rows_excluding_query_location(
        table: "ModalityTable",
        rng: np.random.Generator,
        candidate_rows: np.ndarray | GlobalRowPool,
        k: int,
        *,
        query_lat: float,
        query_lon: float,
        exclude_row: int | None,
    ) -> np.ndarray:
        if candidate_rows.size == 0 or k <= 0:
            return np.empty(0, dtype=np.int64)
        selected: list[int] = []
        maximum_attempts = max(64, 16 * k)
        for _ in range(maximum_attempts):
            if len(selected) == k:
                break
            position = int(rng.integers(candidate_rows.size))
            row = int(candidate_rows[position])
            if exclude_row is not None and row == exclude_row:
                continue
            if (
                float(table.lat[row]) == query_lat
                and float(table.lon[row]) == query_lon
            ):
                continue
            selected.append(row)
        if len(selected) < k:
            def allowed(rows):
                keep = (table.lat[rows] != query_lat) | (table.lon[rows] != query_lon)
                return keep if exclude_row is None else keep & (rows != exclude_row)

            if isinstance(candidate_rows, GlobalRowPool):
                eligible = candidate_rows.filtered_sample(rng, k - len(selected), allowed)
            else:
                eligible = candidate_rows[allowed(candidate_rows)]
            if eligible.size:
                remaining = rng.choice(
                    eligible,
                    size=k - len(selected),
                    replace=eligible.size < k - len(selected),
                )
                selected.extend(np.asarray(remaining, dtype=np.int64).tolist())
        return np.asarray(selected, dtype=np.int64)

    def _h3_context_rows(
        self,
        *,
        modality_id: int,
        table: "ModalityTable",
        context_rows: np.ndarray,
        target_table: "ModalityTable",
        query_row: int,
        parameters: tuple[tuple[int, tuple[int, ...]], ...],
        point_limit: int,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        assert self.h3_context_config is not None
        assert self.h3_context_index is not None
        return self.h3_context_index.select_rows(
            modality_id=modality_id,
            query_lat=float(target_table.lat[query_row]),
            query_lon=float(target_table.lon[query_row]),
            rings_by_resolution=parameters,
            k=point_limit,
            rng=rng,
            candidate_rows=context_rows,
            candidate_lat=table.lat,
            candidate_lon=table.lon,
            exclude_query_location_from_global=self.h3_context_config[
                "exclude_query_location_from_global_fallback"
            ],
        )

    def __getitem__(
        self,
        idx: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        sample_index, schedule_position = self._split_sample_index(idx)
        profile = self._new_item_profile()
        item_start = time.perf_counter() if profile is not None else 0.0

        start = time.perf_counter() if profile is not None else 0.0
        worker_seed = torch.initial_seed() % (2**32)
        rng = self._rng_for_item(sample_index, worker_seed=worker_seed)
        if profile is not None:
            profile["rng_seconds"] += time.perf_counter() - start

        start = time.perf_counter() if profile is not None else 0.0
        target_id, target_table, query_row = self._select_query(
            schedule_position, rng
        )
        if profile is not None:
            profile["query_choice_seconds"] += time.perf_counter() - start
            profile["target_counts"][target_table.name] = (
                profile["target_counts"].get(target_table.name, 0) + 1
            )

        item = self._item_for_query(
            target_id,
            query_row,
            rng,
            profile=profile,
            return_context_provenance=self.return_training_provenance,
        )
        if self.return_training_provenance:
            item = (
                *item,
                torch.tensor(query_row, dtype=torch.long),
                torch.tensor(sample_index, dtype=torch.long),
                torch.tensor(worker_seed, dtype=torch.long),
                torch.tensor(
                    [
                        target_table.depth[query_row],
                        target_table.lat[query_row],
                        target_table.lon[query_row],
                    ],
                    dtype=torch.float32,
                ),
            )
        if profile is not None:
            profile["total_seconds"] += time.perf_counter() - item_start
            self._record_item_profile(profile)
        return item

    def __getitems__(self, indices: list[Any]) -> list[tuple[torch.Tensor, ...]]:
        """Construct a DataLoader batch with grouped exact KD-tree queries.

        PyTorch passes one complete batch of indices to this method. Each sample
        retains its own RNG and the same per-modality RNG call order as
        ``__getitem__``; only deterministic tree queries and output assembly are
        grouped. Unsupported uncommon layouts retain the scalar implementation.
        """
        if (
            not indices
            or not self._batched_getitems_enabled
            or self.dataloader_diagnostics_every > 0
            or self.return_training_provenance
            or self.context_points_per_modality is None
            or not self._identity_task_vectors
        ):
            return [self[idx] for idx in indices]
        if self.row_metadata_resources is not None and any(
            table.row_text_ids is None or table.row_numeric_metadata is None
            for table in self.tables
        ):
            return [self[idx] for idx in indices]

        worker_seed = torch.initial_seed() % (2**32)
        states: list[dict[str, Any]] = []
        for idx in indices:
            sample_index, schedule_position = self._split_sample_index(idx)
            rng = self._rng_for_item(sample_index, worker_seed=worker_seed)
            target_id, target_table, query_row = self._select_query(
                schedule_position, rng
            )
            context_modalities = self._choose_context_modalities(target_id, rng)
            local_context_pool_multiplier = (
                sample_positive_int(self.local_context_pool_multiplier, rng)
                if self.split == "train"
                else 1
            )
            point_limits = context_point_limits(
                self.context_points,
                self.target_context_points,
                target_id,
                context_modalities,
                self.context_points_per_modality,
                self.context_points_by_modality,
                rng if self.split == "train" else None,
            )
            h3_parameters = self._sample_h3_context_parameters(
                target_table, query_row, rng
            )
            states.append(
                {
                    "rng": rng,
                    "target_id": target_id,
                    "target_table": target_table,
                    "query_row": query_row,
                    "query_group_key": self._target_context_group_key(
                        target_id, query_row
                    ),
                    "query_ecef": target_table.ecef[query_row : query_row + 1],
                    "context_modalities": context_modalities,
                    "context_modality_set": set(context_modalities),
                    "point_limits": point_limits,
                    "local_context_pool_multiplier": local_context_pool_multiplier,
                    "h3_parameters": h3_parameters,
                    "rows": {},
                }
            )

        batch_size = len(states)
        numeric_width = (
            int(self.row_metadata_resources["numeric_field_ids"].shape[1])
            if self.row_metadata_resources is not None
            else 0
        )
        outputs = {
            "x_context": np.zeros(
                (batch_size, self.context_points, self.n_features),
                dtype=np.float32,
            ),
            "y_context": np.zeros(
                (batch_size, self.context_points),
                dtype=np.float32 if self.uses_two_hot_context else np.int64,
            ),
            "context_valid": np.zeros(
                (batch_size, self.context_points), dtype=np.bool_
            ),
            "context_row_text_ids": (
                np.full(
                    (batch_size, self.context_points), -1, dtype=np.int64
                )
                if self.row_metadata_resources is not None
                else None
            ),
            "context_row_numeric": (
                np.full(
                    (batch_size, self.context_points, numeric_width),
                    np.nan,
                    dtype=np.float32,
                )
                if self.row_metadata_resources is not None
                else None
            ),
        }
        for batch_index, state in enumerate(states):
            state["batch_index"] = batch_index
            state["output_offset"] = 0
            state["outputs"] = outputs

        def apply_spatial_rows(
            modality_id: int,
            requests: list[dict[str, Any]],
            queried_rows: np.ndarray,
        ) -> None:
            for request, rows in zip(requests, queried_rows, strict=True):
                exclude_row = request["exclude_row"]
                if exclude_row is not None:
                    rows = rows[rows != int(exclude_row)]
                rows = self._filter_target_context_group(
                    modality_id,
                    rows,
                    request["query_group_key"],
                )
                rows = rows[: request["requested_k"]]
                state = request["state"]
                selected_positions = request.get("selected_positions")
                if selected_positions is not None:
                    rows = rows[selected_positions]
                elif request["selection_mode"] is not None:
                    rows = select_local_context_rows(
                        rows,
                        request["point_limit"],
                        request["selection_mode"],
                        state["rng"],
                    )
                else:
                    rows = rows[: request["point_limit"]]
                state["rows"][modality_id] = (
                    self._adjust_context_row_count(
                        rows, request["point_limit"], state["rng"]
                    )
                    if selected_positions is None
                    else rows
                )

        pending_service_queries: list[
            tuple[int, list[dict[str, Any]], np.ndarray, int]
        ] = []

        def planned_context_positions(
            *,
            pool_size: int,
            point_limit: int,
            selection_mode: str | None,
            rng: np.random.Generator,
        ) -> np.ndarray:
            positions = np.arange(pool_size, dtype=np.int64)
            if selection_mode is not None:
                positions = select_local_context_rows(
                    positions, point_limit, selection_mode, rng
                )
            else:
                positions = positions[:point_limit]
            return self._adjust_context_row_count(positions, point_limit, rng)

        for modality_id, table in enumerate(self.tables):
            context_row_count = self._context_row_count(table)
            if context_row_count == 0:
                continue
            requests_by_k: dict[int, list[dict[str, Any]]] = {}
            for state in states:
                if modality_id not in state["context_modality_set"]:
                    continue
                point_limit = state["point_limits"][modality_id]
                if point_limit == 0:
                    continue
                rng = state["rng"]
                exclude_row = (
                    state["query_row"]
                    if table is state["target_table"]
                    else None
                )
                if state["h3_parameters"] is not None:
                    context_rows = self._context_rows(table)
                    rows, _modes = self._h3_context_rows(
                        modality_id=modality_id,
                        table=table,
                        context_rows=context_rows,
                        target_table=state["target_table"],
                        query_row=state["query_row"],
                        parameters=state["h3_parameters"],
                        point_limit=point_limit,
                        rng=rng,
                    )
                    state["rows"][modality_id] = self._filter_target_context_group(
                        modality_id,
                        rows,
                        (
                            state["query_group_key"]
                            if modality_id == state["target_id"]
                            else None
                        ),
                    )
                    continue
                context_path = self._sample_modality_context_path(rng)
                if context_path == "random_global":
                    rows = self._sample_global_rows(
                        table, rng, point_limit, exclude_row, state["target_table"], state["query_row"]
                    )
                    rows = self._filter_target_context_group(
                        modality_id,
                        rows,
                        (
                            state["query_group_key"]
                            if modality_id == state["target_id"]
                            else None
                        ),
                    )
                    state["rows"][modality_id] = self._adjust_context_row_count(
                        rows, point_limit, rng
                    )
                    continue
                if context_path == "h3":
                    context_rows = self._context_rows(table)
                    modality_h3_parameters = self._sample_h3_parameters(
                        state["target_table"], state["query_row"], rng
                    )
                    rows, _modes = self._h3_context_rows(
                        modality_id=modality_id,
                        table=table,
                        context_rows=context_rows,
                        target_table=state["target_table"],
                        query_row=state["query_row"],
                        parameters=modality_h3_parameters,
                        point_limit=point_limit,
                        rng=rng,
                    )
                    state["rows"][modality_id] = self._filter_target_context_group(
                        modality_id,
                        rows,
                        (
                            state["query_group_key"]
                            if modality_id == state["target_id"]
                            else None
                        ),
                    )
                    continue

                selection_probs = (
                    self.target_local_context_selection_probs
                    if table is state["target_table"]
                    else self.local_context_selection_probs
                )
                use_local_selection = (
                    state["local_context_pool_multiplier"] != 1
                    and selection_probs != DEFAULT_LOCAL_CONTEXT_SELECTION_PROBS
                )
                if use_local_selection:
                    selection_mode = self._sample_local_context_selection_mode(
                        target=table is state["target_table"],
                        rng=rng,
                    )
                    requested_k = max(
                        point_limit,
                        point_limit * state["local_context_pool_multiplier"],
                    )
                else:
                    selection_mode = None
                    requested_k = point_limit
                query_group_key = (
                    state["query_group_key"]
                    if modality_id == state["target_id"]
                    else None
                )
                query_k = min(
                    context_row_count,
                    (
                        requested_k
                        + self._target_context_group_count(
                            modality_id, query_group_key
                        )
                        if query_group_key is not None
                        else requested_k + (1 if exclude_row is not None else 0)
                    ),
                )
                selected_positions = None
                if self._spatial_index_client is not None:
                    if query_group_key is not None:
                        forbidden_count = self._target_context_group_count(
                            modality_id, query_group_key
                        )
                    elif exclude_row is not None:
                        if self.query_split_kind != self.context_split_kind:
                            raise RuntimeError(
                                "node-local batched spatial queries require matching "
                                "query/context split kinds when excluding a query row"
                            )
                        forbidden_count = int(self.split in self.context_splits)
                    else:
                        forbidden_count = 0
                    pool_size = min(
                        requested_k,
                        max(0, context_row_count - forbidden_count),
                    )
                    selected_positions = planned_context_positions(
                        pool_size=pool_size,
                        point_limit=point_limit,
                        selection_mode=selection_mode,
                        rng=rng,
                    )
                requests_by_k.setdefault(query_k, []).append(
                    {
                        "state": state,
                        "point_limit": point_limit,
                        "requested_k": requested_k,
                        "exclude_row": exclude_row,
                        "selection_mode": selection_mode,
                        "query_group_key": query_group_key,
                        "selected_positions": selected_positions,
                    }
                )

            grouped_requests = []
            for query_k, requests in requests_by_k.items():
                query_points = np.concatenate(
                    [request["state"]["query_ecef"] for request in requests],
                    axis=0,
                )
                grouped_requests.append((query_k, requests, query_points))
            if self._spatial_index_client is None:
                grouped_results = self._query_context_rows_many(
                    modality_id,
                    [
                        (query_points, query_k)
                        for query_k, _requests, query_points in grouped_requests
                    ],
                )
                for group, queried_rows in zip(
                    grouped_requests, grouped_results, strict=True
                ):
                    _query_k, requests, _query_points = group
                    apply_spatial_rows(modality_id, requests, queried_rows)
                self._write_batched_modality(states, modality_id, table)
            else:
                pending_service_queries.extend(
                    (
                        modality_id,
                        requests,
                        query_points,
                        query_k,
                    )
                    for query_k, requests, query_points in grouped_requests
                )

        if pending_service_queries:
            assert self._spatial_index_client is not None
            results = self._spatial_index_client.query_many(
                [
                    (
                        self.tables[modality_id].name,
                        self._spatial_context_index_key,
                        query_points,
                        query_k,
                    )
                    for modality_id, _requests, query_points, query_k
                    in pending_service_queries
                ],
                include_distances=False,
            )
            for pending, (_distances, queried_rows) in zip(
                pending_service_queries, results, strict=True
            ):
                modality_id, requests, _query_points, _query_k = pending
                apply_spatial_rows(modality_id, requests, queried_rows)
        if self._spatial_index_client is not None:
            for modality_id, table in enumerate(self.tables):
                self._write_batched_modality(states, modality_id, table)

        return [self._assemble_batched_item(state) for state in states]

    @staticmethod
    def _adjust_context_row_count(
        rows: np.ndarray,
        point_limit: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        if rows.size == 0:
            return rows
        if rows.size < point_limit:
            return rng.choice(rows, size=point_limit, replace=True)
        if rows.size > point_limit:
            return rng.choice(rows, size=point_limit, replace=False)
        return rows

    def _write_batched_modality(
        self,
        states: list[dict[str, Any]],
        modality_id: int,
        table: ModalityTable,
    ) -> None:
        source_parts = []
        batch_parts = []
        output_parts = []
        for state in states:
            rows = state["rows"].pop(modality_id, None)
            if rows is None or rows.size == 0:
                continue
            offset = state["output_offset"]
            next_offset = offset + len(rows)
            if next_offset > self.context_points:
                raise RuntimeError(
                    "batched context exceeded its configured maximum length"
                )
            source_parts.append(rows)
            batch_parts.append(
                np.full(len(rows), state["batch_index"], dtype=np.int64)
            )
            output_parts.append(
                np.arange(offset, next_offset, dtype=np.int64)
            )
            state["output_offset"] = next_offset
        if not source_parts:
            return

        source_rows = np.concatenate(source_parts)
        batch_rows = np.concatenate(batch_parts)
        output_rows = np.concatenate(output_parts)
        outputs = states[0]["outputs"]
        outputs["x_context"][batch_rows, output_rows, :3] = (
            table.base_features[source_rows]
        )
        outputs["x_context"][
            batch_rows, output_rows, 3 + modality_id
        ] = 1.0
        outputs["y_context"][batch_rows, output_rows] = encode_context_values(
            table,
            source_rows,
            uses_two_hot_context=self.uses_two_hot_context,
        )
        outputs["context_valid"][batch_rows, output_rows] = True
        context_row_text_ids = outputs["context_row_text_ids"]
        if context_row_text_ids is not None:
            assert table.row_text_ids is not None
            assert table.row_numeric_metadata is not None
            context_row_text_ids[batch_rows, output_rows] = (
                table.row_text_ids[source_rows]
            )
            context_row_numeric = outputs["context_row_numeric"]
            assert context_row_numeric is not None
            table_numeric_width = table.row_numeric_metadata.shape[1]
            context_row_numeric[
                batch_rows, output_rows, :table_numeric_width
            ] = table.row_numeric_metadata[source_rows]

    def _assemble_batched_item(
        self, state: dict[str, Any]
    ) -> tuple[torch.Tensor, ...]:
        outputs = state["outputs"]
        batch_index = state["batch_index"]
        x_context = outputs["x_context"][batch_index]
        y_context = outputs["y_context"][batch_index]
        context_valid = outputs["context_valid"][batch_index]
        context_row_text_ids = (
            outputs["context_row_text_ids"][batch_index]
            if outputs["context_row_text_ids"] is not None
            else None
        )
        context_row_numeric = (
            outputs["context_row_numeric"][batch_index]
            if outputs["context_row_numeric"] is not None
            else None
        )

        target_id = state["target_id"]
        target_table = state["target_table"]
        query_row = state["query_row"]
        query_x = target_table.feature_at(query_row, target_table.task_vector)
        target_class = int(target_table.class_ids[query_row])
        raw_numeric = (
            float(target_table.values[query_row])
            if target_table.spec.target_kind == "continuous"
            else float("nan")
        )
        item: tuple[torch.Tensor, ...] = (
            torch.from_numpy(x_context),
            torch.from_numpy(y_context),
            torch.from_numpy(query_x),
            torch.tensor(target_class, dtype=torch.long),
            torch.tensor(target_id, dtype=torch.long),
            torch.tensor(raw_numeric, dtype=torch.float32),
            torch.from_numpy(context_valid),
        )
        if self.row_metadata_resources is not None:
            assert context_row_text_ids is not None
            assert context_row_numeric is not None
            query_row_text_id, query_row_numeric = select_query_row_metadata(
                target_table,
                query_row,
                target_id,
                self.row_metadata_resources,
            )
            item = (
                *item,
                torch.from_numpy(context_row_text_ids),
                torch.tensor(query_row_text_id, dtype=torch.long),
                torch.from_numpy(context_row_numeric),
                torch.from_numpy(query_row_numeric),
            )
        return item

    def item_for_training_sample(
        self,
        idx: int,
        worker_seed: int,
        epoch: int,
    ) -> tuple[torch.Tensor, ...]:
        """Reconstruct a sampled training item from logged provenance."""
        rng = self._rng_for_item(idx, worker_seed=worker_seed, epoch=epoch)
        query_modality_ids, query_modality_probs = self.query_sampling_for_epoch(epoch)
        target_id = int(rng.choice(query_modality_ids, p=query_modality_probs))
        target_table = self.tables[target_id]
        query_candidates = self._query_rows(target_table)
        query_row = int(rng.choice(query_candidates))
        return self._item_for_query(target_id, query_row, rng)

    def item_for_query(
        self,
        target_id: int,
        query_row: int,
        idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build a deterministic item for an explicitly selected query row."""
        if target_id not in self.query_modality_ids:
            raise ValueError(f"modality {target_id} is not enabled for queries")
        target_table = self.tables[target_id]
        if not 0 <= query_row < len(target_table.values):
            raise IndexError(f"query row {query_row} is out of range")
        return self._item_for_query(target_id, query_row, self._rng_for_item(idx))

    def _item_for_query(
        self,
        target_id: int,
        query_row: int,
        rng: np.random.Generator,
        profile: dict[str, Any] | None = None,
        return_context_provenance: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        target_table = self.tables[target_id]
        query_ecef = target_table.ecef[query_row : query_row + 1]
        query_group_key = self._target_context_group_key(target_id, query_row)

        start = time.perf_counter() if profile is not None else 0.0
        context_modalities = self._choose_context_modalities(target_id, rng)
        local_context_pool_multiplier = (
            sample_positive_int(self.local_context_pool_multiplier, rng)
            if self.split == "train"
            else 1
        )
        point_limits = context_point_limits(
            self.context_points,
            self.target_context_points,
            target_id,
            context_modalities,
            self.context_points_per_modality,
            self.context_points_by_modality,
            rng if self.split == "train" else None,
        )
        h3_parameters = self._sample_h3_context_parameters(
            target_table, query_row, rng
        )
        selected_target_context_points = (
            point_limits.get(target_id)
            if self.target_context_points is not None and target_id in point_limits
            else None
        )
        if profile is not None:
            profile["context_setup_seconds"] += time.perf_counter() - start
            profile["context_modality_count"] += len(context_modalities)

        x_parts = []
        y_parts = []
        modality_parts = []
        context_row_parts = []
        context_selection_mode_parts = []
        row_text_parts = []
        row_numeric_parts = []
        for modality_id in context_modalities:
            point_limit = point_limits[modality_id]
            if point_limit == 0:
                continue
            table = self.tables[modality_id]
            start = time.perf_counter() if profile is not None else 0.0
            context_row_count = self._context_row_count(table)
            if profile is not None:
                profile["context_rows_seconds"] += time.perf_counter() - start
            if context_row_count == 0:
                continue
            exclude_row = query_row if table is target_table else None
            start = time.perf_counter() if profile is not None else 0.0
            row_selection_modes: np.ndarray | None = None
            using_h3_context = h3_parameters is not None
            if h3_parameters is not None:
                context_rows = self._context_rows(table)
                rows, row_selection_modes = self._h3_context_rows(
                    modality_id=modality_id,
                    table=table,
                    context_rows=context_rows,
                    target_table=target_table,
                    query_row=query_row,
                    parameters=h3_parameters,
                    point_limit=point_limit,
                    rng=rng,
                )
                query_kind = "h3"
            else:
                context_path = self._sample_modality_context_path(rng)
                if context_path == "random_global":
                    rows = self._sample_global_rows(
                        table, rng, point_limit, exclude_row, target_table, query_row
                    )
                    query_kind = "random"
                elif context_path == "h3":
                    context_rows = self._context_rows(table)
                    modality_h3_parameters = self._sample_h3_parameters(
                        target_table, query_row, rng
                    )
                    rows, row_selection_modes = self._h3_context_rows(
                        modality_id=modality_id,
                        table=table,
                        context_rows=context_rows,
                        target_table=target_table,
                        query_row=query_row,
                        parameters=modality_h3_parameters,
                        point_limit=point_limit,
                        rng=rng,
                    )
                    using_h3_context = True
                    query_kind = "h3"
                else:
                    selection_probs = (
                        self.target_local_context_selection_probs
                        if table is target_table
                        else self.local_context_selection_probs
                    )
                    use_local_context_selection = (
                        local_context_pool_multiplier != 1
                        and selection_probs != DEFAULT_LOCAL_CONTEXT_SELECTION_PROBS
                    )
                    if query_group_key is not None and modality_id == target_id:
                        selection_mode = (
                            self._sample_local_context_selection_mode(
                                target=True,
                                rng=rng,
                            )
                            if use_local_context_selection
                            else None
                        )
                        requested_k = (
                            max(
                                point_limit,
                                point_limit * local_context_pool_multiplier,
                            )
                            if use_local_context_selection
                            else point_limit
                        )
                        rows = self._local_target_context_rows_to_point(
                            modality_id=modality_id,
                            table=table,
                            query_ecef=query_ecef,
                            context_row_count=context_row_count,
                            point_limit=point_limit,
                            requested_k=requested_k,
                            selection_mode=selection_mode,
                            rng=rng,
                            query_group_key=query_group_key,
                        )
                        query_kind = (
                            "nearest"
                            if selection_mode is None
                            else f"local_{selection_mode}"
                        )
                    elif not use_local_context_selection:
                        query_k = min(
                            context_row_count,
                            point_limit + (1 if exclude_row is not None else 0),
                        )
                        queried = self._query_context_rows_to_points(
                            modality_id, query_ecef, query_k
                        )
                        rows = (
                            queried[0]
                            if len(queried)
                            else np.empty(0, dtype=np.int64)
                        )
                        if exclude_row is not None:
                            rows = rows[rows != int(exclude_row)]
                        rows = rows[:point_limit]
                        query_kind = "nearest"
                    else:
                        selection_mode = self._sample_local_context_selection_mode(
                            target=table is target_table,
                            rng=rng,
                        )
                        requested_k = max(
                            point_limit,
                            point_limit * local_context_pool_multiplier,
                        )
                        query_k = min(
                            context_row_count,
                            requested_k + (1 if exclude_row is not None else 0),
                        )
                        queried = self._query_context_rows_to_points(
                            modality_id, query_ecef, query_k
                        )
                        rows = (
                            queried[0]
                            if len(queried)
                            else np.empty(0, dtype=np.int64)
                        )
                        if exclude_row is not None:
                            rows = rows[rows != int(exclude_row)]
                        rows = select_local_context_rows(
                            rows[:requested_k], point_limit, selection_mode, rng
                        )
                        query_kind = f"local_{selection_mode}"
            if query_group_key is not None and modality_id == target_id:
                rows = self._filter_target_context_group(
                    modality_id, rows, query_group_key
                )
            if profile is not None:
                elapsed = time.perf_counter() - start
                profile["context_query_seconds"] += elapsed
                query_key = f"{table.name}:{query_kind}"
                profile["context_query_by_modality"][query_key] = (
                    profile["context_query_by_modality"].get(query_key, 0.0) + elapsed
                )
                profile["context_query_counts"][query_key] = (
                    profile["context_query_counts"].get(query_key, 0) + 1
                )
            if rows.size == 0:
                continue
            start = time.perf_counter() if profile is not None else 0.0
            if not using_h3_context:
                if rows.size < point_limit:
                    rows = rng.choice(rows, size=point_limit, replace=True)
                elif rows.size > point_limit:
                    rows = rng.choice(rows, size=point_limit, replace=False)
            if profile is not None:
                profile["row_adjust_seconds"] += time.perf_counter() - start

            start = time.perf_counter() if profile is not None else 0.0
            task_features = np.broadcast_to(
                table.task_vector,
                (len(rows), len(table.task_vector)),
            )
            x = np.concatenate([table.base_features[rows], task_features], axis=1)
            y = encode_context_values(
                table,
                rows,
                uses_two_hot_context=self.uses_two_hot_context,
            )
            x_parts.append(x)
            y_parts.append(y)
            modality_parts.append(np.full(len(rows), modality_id, dtype=np.int64))
            if return_context_provenance:
                context_row_parts.append(np.asarray(rows, dtype=np.int64))
                context_selection_mode_parts.append(
                    row_selection_modes
                    if row_selection_modes is not None
                    else np.full(
                        len(rows),
                        CONTEXT_SELECTION_MODES[query_kind],
                        dtype=np.int8,
                    )
                )
            if table.row_text_ids is not None:
                row_text_parts.append(table.row_text_ids[rows])
            if table.row_numeric_metadata is not None:
                row_numeric_parts.append(table.row_numeric_metadata[rows])
            if profile is not None:
                profile["feature_assembly_seconds"] += time.perf_counter() - start

        start = time.perf_counter() if profile is not None else 0.0
        if x_parts:
            x_context = np.concatenate(x_parts, axis=0)
            y_context = np.concatenate(y_parts, axis=0)
            context_modality_ids = np.concatenate(modality_parts, axis=0)
            if return_context_provenance:
                context_rows = np.concatenate(context_row_parts, axis=0)
                context_selection_modes = np.concatenate(
                    context_selection_mode_parts, axis=0
                )
            context_row_text_ids = (
                np.concatenate(row_text_parts, axis=0)
                if row_text_parts
                else None
            )
            if row_numeric_parts:
                numeric_width = int(
                    self.row_metadata_resources["numeric_field_ids"].shape[1]
                )
                context_row_numeric = np.full(
                    (sum(part.shape[0] for part in row_numeric_parts), numeric_width),
                    np.nan,
                    dtype=np.float32,
                )
                offset = 0
                for part in row_numeric_parts:
                    next_offset = offset + part.shape[0]
                    context_row_numeric[offset:next_offset, : part.shape[1]] = part
                    offset = next_offset
            else:
                context_row_numeric = None
            if len(x_context) > self.context_points:
                selected = select_context_indices(
                    context_modality_ids,
                    self.context_points,
                    selected_target_context_points,
                    target_id,
                    rng,
                )
                x_context = x_context[selected]
                y_context = y_context[selected]
                if context_row_text_ids is not None:
                    context_row_text_ids = context_row_text_ids[selected]
                if context_row_numeric is not None:
                    context_row_numeric = context_row_numeric[selected]
                if return_context_provenance:
                    context_rows = context_rows[selected]
                    context_selection_modes = context_selection_modes[selected]
        else:
            x_context = np.zeros((0, self.n_features), dtype=np.float32)
            y_context = np.zeros(
                0, dtype=np.float32 if self.uses_two_hot_context else np.int64
            )
            context_row_text_ids = (
                np.zeros(0, dtype=np.int64)
                if self.row_metadata_resources is not None
                else None
            )
            context_row_numeric = (
                np.empty(
                    (0, self.row_metadata_resources["numeric_field_ids"].shape[1]),
                    dtype=np.float32,
                )
                if self.row_metadata_resources is not None
                else None
            )
            if return_context_provenance:
                context_rows = np.zeros(0, dtype=np.int64)
                context_selection_modes = np.zeros(0, dtype=np.int8)

        context_valid = np.zeros(self.context_points, dtype=np.bool_)
        context_valid[: len(x_context)] = True
        if len(x_context) < self.context_points:
            pad = self.context_points - len(x_context)
            x_context = np.pad(x_context, ((0, pad), (0, 0)))
            y_context = np.pad(y_context, (0, pad))
            if context_row_text_ids is not None:
                context_row_text_ids = np.pad(
                    context_row_text_ids,
                    (0, pad),
                    constant_values=-1,
                )
            if context_row_numeric is not None:
                context_row_numeric = np.pad(
                    context_row_numeric,
                    ((0, pad), (0, 0)),
                    constant_values=np.nan,
                )
            if return_context_provenance:
                context_rows = np.pad(
                    context_rows, (0, pad), constant_values=-1
                )
                context_selection_modes = np.pad(
                    context_selection_modes, (0, pad), constant_values=-1
                )
        if profile is not None:
            profile["context_combine_seconds"] += time.perf_counter() - start

        start = time.perf_counter() if profile is not None else 0.0
        query_x = target_table.feature_at(query_row, target_table.task_vector)
        target_class = int(target_table.class_ids[query_row])
        raw_numeric = (
            float(target_table.values[query_row])
            if target_table.spec.target_kind == "continuous"
            else float("nan")
        )

        item = (
            torch.from_numpy(x_context),
            torch.from_numpy(y_context),
            torch.from_numpy(query_x),
            torch.tensor(target_class, dtype=torch.long),
            torch.tensor(target_id, dtype=torch.long),
            torch.tensor(raw_numeric, dtype=torch.float32),
            torch.from_numpy(context_valid),
        )
        if self.row_metadata_resources is not None:
            assert context_row_text_ids is not None
            assert context_row_numeric is not None
            query_row_text_id, query_row_numeric = select_query_row_metadata(
                target_table,
                query_row,
                target_id,
                self.row_metadata_resources,
            )
            item = (
                *item,
                torch.from_numpy(context_row_text_ids),
                torch.tensor(query_row_text_id, dtype=torch.long),
                torch.from_numpy(context_row_numeric),
                torch.from_numpy(query_row_numeric),
            )
        if return_context_provenance:
            item = (
                *item,
                torch.from_numpy(context_rows),
                torch.from_numpy(context_selection_modes),
            )
        if profile is not None:
            profile["tensor_seconds"] += time.perf_counter() - start
        return item

    def _new_item_profile(self) -> dict[str, Any] | None:
        if self.dataloader_diagnostics_every <= 0:
            return None
        return {
            "total_seconds": 0.0,
            "rng_seconds": 0.0,
            "query_choice_seconds": 0.0,
            "context_setup_seconds": 0.0,
            "context_rows_seconds": 0.0,
            "context_query_seconds": 0.0,
            "row_adjust_seconds": 0.0,
            "feature_assembly_seconds": 0.0,
            "context_combine_seconds": 0.0,
            "tensor_seconds": 0.0,
            "context_modality_count": 0,
            "target_counts": {},
            "context_query_by_modality": {},
            "context_query_counts": {},
        }

    def _record_item_profile(self, profile: dict[str, Any]) -> None:
        state = self._dataloader_diagnostic_state
        if state is None:
            worker = get_worker_info()
            state = {
                "count": 0,
                "worker_id": "main" if worker is None else worker.id,
                "pid": os.getpid(),
                "seconds": {
                    key: 0.0
                    for key in (
                        "total_seconds",
                        "rng_seconds",
                        "query_choice_seconds",
                        "context_setup_seconds",
                        "context_rows_seconds",
                        "context_query_seconds",
                        "row_adjust_seconds",
                        "feature_assembly_seconds",
                        "context_combine_seconds",
                        "tensor_seconds",
                    )
                },
                "context_modality_count": 0,
                "target_counts": {},
                "context_query_by_modality": {},
                "context_query_counts": {},
            }
            self._dataloader_diagnostic_state = state

        state["count"] += 1
        for key, value in profile.items():
            if key in state["seconds"]:
                state["seconds"][key] += float(value)
        state["context_modality_count"] += int(profile["context_modality_count"])
        for key, value in profile["target_counts"].items():
            state["target_counts"][key] = state["target_counts"].get(key, 0) + value
        for key, value in profile["context_query_by_modality"].items():
            state["context_query_by_modality"][key] = (
                state["context_query_by_modality"].get(key, 0.0) + value
            )
        for key, value in profile["context_query_counts"].items():
            state["context_query_counts"][key] = (
                state["context_query_counts"].get(key, 0) + value
            )

        interval = self.dataloader_diagnostics_every
        if state["count"] % interval:
            return

        count = state["count"]
        seconds = state["seconds"]

        def avg_ms(key: str) -> float:
            return 1000.0 * float(seconds[key]) / max(count, 1)

        query_parts = []
        for key in sorted(state["context_query_by_modality"]):
            total = float(state["context_query_by_modality"][key])
            query_count = int(state["context_query_counts"].get(key, 0))
            query_parts.append(
                f"{key}:count={query_count},avg_ms={1000.0 * total / max(query_count, 1):.3f}"
            )
        target_parts = [
            f"{key}:{value}" for key, value in sorted(state["target_counts"].items())
        ]
        print(
            "[dataloader] "
            f"split={self.split} worker={state['worker_id']} pid={state['pid']} "
            f"items={count} avg_total_ms={avg_ms('total_seconds'):.3f} "
            f"avg_rng_ms={avg_ms('rng_seconds'):.3f} "
            f"avg_query_choice_ms={avg_ms('query_choice_seconds'):.3f} "
            f"avg_context_setup_ms={avg_ms('context_setup_seconds'):.3f} "
            f"avg_context_rows_ms={avg_ms('context_rows_seconds'):.3f} "
            f"avg_context_query_ms={avg_ms('context_query_seconds'):.3f} "
            f"avg_row_adjust_ms={avg_ms('row_adjust_seconds'):.3f} "
            f"avg_feature_assembly_ms={avg_ms('feature_assembly_seconds'):.3f} "
            f"avg_context_combine_ms={avg_ms('context_combine_seconds'):.3f} "
            f"avg_tensor_ms={avg_ms('tensor_seconds'):.3f} "
            f"avg_context_modalities={state['context_modality_count'] / max(count, 1):.2f} "
            f"targets={{{', '.join(target_parts)}}} "
            f"context_queries={{{'; '.join(query_parts)}}}",
            flush=True,
        )
