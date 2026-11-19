from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import h3.api.basic_int as h3
import joblib
import numpy as np

from badbatch.schema import CONTEXT_SELECTION_MODES
from table_cache import table_cache_signature


H3_CONTEXT_CACHE_SCHEMA_VERSION = 1
DEFAULT_H3_STARTING_RESOLUTIONS = tuple(range(1, 8))
DEFAULT_H3_RING_DISTANCES = (1, 2)
H3_RING_MODE = CONTEXT_SELECTION_MODES["h3"]
H3_GLOBAL_MODE = CONTEXT_SELECTION_MODES["h3_global"]


def _normalize_choices(
    value: Any,
    *,
    name: str,
    minimum: int,
    maximum: int | None = None,
) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{name} must be a non-empty list of integers")
    result = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(f"{name} values must be integers")
        if item < minimum or (maximum is not None and item > maximum):
            qualifier = (
                f"between {minimum} and {maximum}"
                if maximum is not None
                else f"at least {minimum}"
            )
            raise ValueError(f"{name} values must be {qualifier}")
        result.append(int(item))
    if len(set(result)) != len(result):
        raise ValueError(f"{name} values must be unique")
    return tuple(result)


def _normalize_probabilities(
    value: Any, choices: tuple[int, ...], *, name: str
) -> np.ndarray:
    if value is None or (isinstance(value, str) and value == "uniform"):
        return np.full(len(choices), 1.0 / len(choices), dtype=np.float64)
    probabilities = np.asarray(value, dtype=np.float64)
    if probabilities.shape != (len(choices),):
        raise ValueError(f"{name} must contain one value per choice")
    if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0.0):
        raise ValueError(f"{name} values must be finite and non-negative")
    total = float(probabilities.sum())
    if total <= 0.0:
        raise ValueError(f"{name} must contain a positive probability")
    return probabilities / total


def normalize_h3_context_config(raw: Any) -> dict[str, Any] | None:
    if raw is None or raw is False:
        return None
    if not isinstance(raw, dict):
        raise TypeError("data.h3_context must be a mapping or false")
    allowed = {
        "cache_path",
        "example_probability",
        "modality_probability",
        "starting_resolutions",
        "starting_resolution_probabilities",
        "ring_distances",
        "ring_distance_probabilities",
        "minimum_resolution",
        "exclude_query_location_from_global_fallback",
    }
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"unknown data.h3_context keys: {unknown}")
    cache_path = raw.get("cache_path")
    if not isinstance(cache_path, str) or not cache_path:
        raise ValueError("data.h3_context.cache_path must be a non-empty path string")
    probability = float(raw.get("example_probability", 0.0))
    if not np.isfinite(probability) or not 0.0 <= probability <= 1.0:
        raise ValueError("data.h3_context.example_probability must be between 0 and 1")
    modality_probability = float(raw.get("modality_probability", 0.0))
    if (
        not np.isfinite(modality_probability)
        or not 0.0 <= modality_probability <= 1.0
    ):
        raise ValueError(
            "data.h3_context.modality_probability must be between 0 and 1"
        )
    resolutions = _normalize_choices(
        raw.get("starting_resolutions", DEFAULT_H3_STARTING_RESOLUTIONS),
        name="data.h3_context.starting_resolutions",
        minimum=0,
        maximum=15,
    )
    minimum_resolution = raw.get("minimum_resolution", min(resolutions))
    if isinstance(minimum_resolution, bool) or not isinstance(minimum_resolution, int):
        raise ValueError("data.h3_context.minimum_resolution must be an integer")
    if not 0 <= minimum_resolution <= min(resolutions):
        raise ValueError(
            "data.h3_context.minimum_resolution must be between 0 and the smallest starting resolution"
        )
    ring_distances = _normalize_choices(
        raw.get("ring_distances", DEFAULT_H3_RING_DISTANCES),
        name="data.h3_context.ring_distances",
        minimum=1,
    )
    return {
        "cache_path": cache_path,
        "example_probability": probability,
        "modality_probability": modality_probability,
        "starting_resolutions": resolutions,
        "starting_resolution_probabilities": _normalize_probabilities(
            raw.get("starting_resolution_probabilities"),
            resolutions,
            name="data.h3_context.starting_resolution_probabilities",
        ),
        "ring_distances": ring_distances,
        "ring_distance_probabilities": _normalize_probabilities(
            raw.get("ring_distance_probabilities"),
            ring_distances,
            name="data.h3_context.ring_distance_probabilities",
        ),
        "minimum_resolution": int(minimum_resolution),
        "exclude_query_location_from_global_fallback": bool(
            raw.get("exclude_query_location_from_global_fallback", True)
        ),
    }


def configured_h3_context_cache_path(
    config: dict[str, Any], *, config_path: str | Path | None = None
) -> Path | None:
    normalized = normalize_h3_context_config(config.get("data", {}).get("h3_context"))
    if normalized is None:
        return None
    path = Path(normalized["cache_path"]).expanduser()
    if path.is_absolute():
        return path
    candidates = [Path.cwd() / path]
    if config_path is not None:
        candidates.append(Path(config_path).resolve().parent / path)
    return next(
        (candidate.resolve() for candidate in candidates if candidate.exists()),
        candidates[0].resolve(),
    )


def h3_context_cache_signature(
    config: dict[str, Any], row_metadata_resources: dict[str, Any] | None
) -> tuple[str, dict[str, Any]]:
    normalized = normalize_h3_context_config(config["data"].get("h3_context"))
    if normalized is None:
        raise ValueError("data.h3_context must be enabled")
    _table_signature, table_details = table_cache_signature(
        config, row_metadata_resources
    )
    indexed_resolutions = list(
        range(
            normalized["minimum_resolution"],
            max(normalized["starting_resolutions"]) + 1,
        )
    )
    payload = {
        "schema_version": H3_CONTEXT_CACHE_SCHEMA_VERSION,
        "table_cache_signature_payload": table_details,
        "context_splits": config["data"].get("train_context_splits", ["train"]),
        "context_split_kind": config["data"].get(
            "context_split_kind", config["data"].get("split_kind", "block")
        ),
        "resolutions": indexed_resolutions,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest(), payload


def build_h3_table_index(
    lat: np.ndarray,
    lon: np.ndarray,
    candidate_rows: np.ndarray,
    resolutions: list[int] | tuple[int, ...],
) -> dict[str, dict[str, np.ndarray]]:
    candidate_rows = np.asarray(candidate_rows, dtype=np.int64)
    if candidate_rows.size > np.iinfo(np.uint32).max:
        raise ValueError(
            "H3 indexes currently support at most 2^32-1 rows per modality"
        )
    result: dict[str, dict[str, np.ndarray]] = {}
    for resolution in resolutions:
        cells = np.fromiter(
            (
                h3.latlng_to_cell(float(lat[row]), float(lon[row]), int(resolution))
                for row in candidate_rows
            ),
            dtype=np.uint64,
            count=candidate_rows.size,
        )
        order = np.argsort(cells, kind="stable")
        sorted_cells = cells[order]
        unique_cells, starts = np.unique(sorted_cells, return_index=True)
        offsets = np.empty(unique_cells.size + 1, dtype=np.uint32)
        offsets[:-1] = starts.astype(np.uint32, copy=False)
        offsets[-1] = candidate_rows.size
        result[str(resolution)] = {
            "cells": unique_cells,
            "offsets": offsets,
            "rows": candidate_rows[order].astype(np.uint32, copy=False),
        }
    return result


def write_h3_context_cache(
    path: str | Path,
    dataset: Any,
    config: dict[str, Any],
) -> Path:
    normalized = normalize_h3_context_config(config["data"].get("h3_context"))
    if normalized is None:
        raise ValueError("data.h3_context must be enabled")
    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    signature, signature_payload = h3_context_cache_signature(
        config, dataset.row_metadata_resources
    )
    resolutions = signature_payload["resolutions"]
    tables = {}
    for table in dataset.tables:
        rows = dataset._context_rows(table)
        tables[table.name] = build_h3_table_index(
            table.lat, table.lon, rows, resolutions
        )
        if dataset.diagnostics:
            print(
                f"[h3] indexed modality={table.name} rows={rows.size} resolutions={resolutions}",
                flush=True,
            )
    payload = {
        "schema_version": H3_CONTEXT_CACHE_SCHEMA_VERSION,
        "signature": signature,
        "signature_payload": signature_payload,
        "modality_names": list(dataset.modality_names),
        "tables": tables,
    }
    temporary = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
    try:
        joblib.dump(payload, temporary, compress=0, protocol=5)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return destination


class H3ContextIndex:
    def __init__(self, payload: dict[str, Any]):
        self.tables = payload["tables"]
        self.modality_names = payload["modality_names"]

    @staticmethod
    def _segments(
        index: dict[str, np.ndarray], cells: tuple[int, ...]
    ) -> tuple[np.ndarray, np.ndarray]:
        indexed_cells = index["cells"]
        requested = np.asarray(cells, dtype=np.uint64)
        positions = np.searchsorted(indexed_cells, requested)
        valid = positions < indexed_cells.size
        positions = positions[valid]
        requested = requested[valid]
        positions = positions[indexed_cells[positions] == requested]
        return index["offsets"][positions], index["offsets"][positions + 1]

    @staticmethod
    def rings_for_query(
        query_lat: float,
        query_lon: float,
        starting_resolution: int,
        minimum_resolution: int,
        ring_distance: int,
    ) -> tuple[tuple[int, tuple[int, ...]], ...]:
        return tuple(
            (
                resolution,
                tuple(
                    h3.grid_ring(
                        h3.latlng_to_cell(query_lat, query_lon, resolution),
                        ring_distance,
                    )
                ),
            )
            for resolution in range(
                starting_resolution, minimum_resolution - 1, -1
            )
        )

    @staticmethod
    def _sample_segments(
        index: dict[str, np.ndarray],
        starts: np.ndarray,
        ends: np.ndarray,
        k: int,
        rng: np.random.Generator,
        excluded: set[int],
    ) -> list[int]:
        lengths = ends.astype(np.int64) - starts.astype(np.int64)
        total = int(lengths.sum())
        if total == 0 or k <= 0:
            return []
        cumulative = np.cumsum(lengths)
        attempted: set[int] = set()
        selected: list[int] = []
        while len(selected) < k and len(attempted) < total:
            flat = int(rng.integers(total))
            if flat in attempted:
                continue
            attempted.add(flat)
            segment = int(np.searchsorted(cumulative, flat, side="right"))
            previous = 0 if segment == 0 else int(cumulative[segment - 1])
            position = int(starts[segment]) + flat - previous
            row = int(index["rows"][position])
            if row not in excluded:
                excluded.add(row)
                selected.append(row)
        return selected

    def select_rows(
        self,
        *,
        modality_id: int,
        query_lat: float,
        query_lon: float,
        rings_by_resolution: tuple[tuple[int, tuple[int, ...]], ...],
        k: int,
        rng: np.random.Generator,
        candidate_rows: np.ndarray,
        candidate_lat: np.ndarray,
        candidate_lon: np.ndarray,
        exclude_query_location_from_global: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        table_indexes = self.tables[self.modality_names[modality_id]]
        selected: list[int] = []
        excluded: set[int] = set()
        modes: list[int] = []
        for resolution, ring_cells in rings_by_resolution:
            index = table_indexes[str(resolution)]
            starts, ends = self._segments(index, ring_cells)
            rows = self._sample_segments(
                index, starts, ends, k - len(selected), rng, excluded
            )
            selected.extend(rows)
            modes.extend([H3_RING_MODE] * len(rows))
            if len(selected) == k:
                break

        attempts = 0
        maximum_attempts = max(64, 16 * (k - len(selected)))
        while (
            len(selected) < k
            and attempts < maximum_attempts
            and candidate_rows.size
        ):
            attempts += 1
            row = int(candidate_rows[int(rng.integers(candidate_rows.size))])
            if row in excluded:
                continue
            if exclude_query_location_from_global and (
                float(candidate_lat[row]) == query_lat
                and float(candidate_lon[row]) == query_lon
            ):
                continue
            excluded.add(row)
            selected.append(row)
            modes.append(H3_GLOBAL_MODE)
        return np.asarray(selected, dtype=np.int64), np.asarray(modes, dtype=np.int8)


def load_h3_context_cache(
    path: str | Path,
    config: dict[str, Any],
    row_metadata_resources: dict[str, Any] | None,
) -> H3ContextIndex:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(
            f"H3 context cache does not exist: {source}; build it with "
            "`uv run python utils/build_h3_context_cache.py --config <config>`"
        )
    payload = joblib.load(source, mmap_mode="r")
    if (
        not isinstance(payload, dict)
        or payload.get("schema_version") != H3_CONTEXT_CACHE_SCHEMA_VERSION
    ):
        raise ValueError(f"H3 context cache schema is stale or invalid: {source}")
    expected_signature, _details = h3_context_cache_signature(
        config, row_metadata_resources
    )
    if payload.get("signature") != expected_signature:
        raise ValueError(
            "H3 context cache is stale for the configured data/settings: "
            f"{source}; rebuild it"
        )
    expected_names = [item["name"] for item in config["data"]["modalities"]]
    if payload.get("modality_names") != expected_names:
        raise ValueError(f"H3 context cache modalities do not match config: {source}")
    return H3ContextIndex(payload)
