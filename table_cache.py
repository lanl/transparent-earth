from __future__ import annotations

import copy
import hashlib
import json
import os
import pickle
import resource
from pathlib import Path
from typing import Any, Iterable

import joblib
from joblib.numpy_pickle import NumpyPickler
import numpy as np

from data import ModalityTable


TABLE_CACHE_SCHEMA_VERSION = 3
MIN_TABLE_CACHE_NOFILE_LIMIT = 65_536
RUNTIME_MODALITY_DEFAULTS = {
    "loss_weight": 1.0,
    "loss_mix": None,
    "query_weight": 1.0,
    "query_start_epoch": 0,
    "adaptive_query_sampling": True,
    "target_modality_drop_prob": None,
    "validation_context_policy": None,
    "exclude_context_modalities": (),
    "context_points": None,
}
RUNTIME_MODALITY_FIELDS = tuple(RUNTIME_MODALITY_DEFAULTS)
RANK_LOCAL_HOT_ARRAY_FIELDS = (
    "base_features",
    "ecef",
    "class_ids",
    "row_text_ids",
    "row_numeric_metadata",
)


def ensure_table_cache_file_descriptor_limit(
    minimum: int = MIN_TABLE_CACHE_NOFILE_LIMIT,
) -> tuple[int, int]:
    """Raise the soft descriptor limit before opening many mmap arrays."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft >= minimum:
        return soft, hard
    if hard < minimum:
        raise RuntimeError(
            f"open-file hard limit {hard} is below the required minimum {minimum}"
        )
    resource.setrlimit(resource.RLIMIT_NOFILE, (minimum, hard))
    return minimum, hard


def _without_runtime_modality_fields(payload: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(payload)
    normalized["modalities"] = [
        {
            key: value
            for key, value in modality.items()
            if key not in RUNTIME_MODALITY_FIELDS
        }
        for modality in payload["modalities"]
    ]
    return normalized


def normalized_table_cache_signature_for_catalog_extension(
    payload: dict[str, Any], catalog_path: str | Path
) -> dict[str, Any]:
    """Ignore runtime fields and only the row-catalog file stat identity.

    Callers must provide row-metadata resources that have already validated
    the configured modalities' catalog projection against the unchanged
    embedding cache. This admits append-only additions for unrelated
    modalities without masking changes to source data, preprocessing, or the
    row-metadata embedding and metadata-cache files.
    """
    normalized = copy.deepcopy(_without_runtime_modality_fields(payload))
    resolved_catalog = str(Path(catalog_path).expanduser().resolve())
    for identity in normalized.get("row_metadata_files", []):
        if identity.get("path") == resolved_catalog:
            identity.clear()
            identity["path"] = resolved_catalog
    return normalized


def configured_table_cache_path(
    config: dict[str, Any],
    *,
    config_path: str | Path | None = None,
) -> Path | None:
    raw = config.get("data", {}).get("table_cache")
    if raw is None or raw is False:
        return None
    if isinstance(raw, str):
        path = raw
    elif isinstance(raw, dict) and isinstance(raw.get("path"), str):
        path = raw["path"]
    else:
        raise ValueError(
            "data.table_cache must be a path string, mapping with path, or false"
        )
    resolved = Path(path).expanduser()
    if resolved.is_absolute():
        return resolved
    candidates = [Path.cwd() / resolved]
    if config_path is not None:
        candidates.append(Path(config_path).resolve().parent / resolved)
    return next(
        (candidate.resolve() for candidate in candidates if candidate.exists()),
        candidates[0].resolve(),
    )


def _file_identity(path: str | Path) -> dict[str, Any]:
    resolved = Path(path).expanduser().resolve()
    stat = resolved.stat()
    return {
        "path": str(resolved),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def table_cache_signature_payload(
    config: dict[str, Any],
    row_metadata_resources: dict[str, Any] | None,
) -> dict[str, Any]:
    data = config["data"]
    modalities = data["modalities"]
    sources_by_path = {}
    for spec in modalities:
        identity = _file_identity(spec["path"])
        sources_by_path[identity["path"]] = identity
    sources = sorted(sources_by_path.values(), key=lambda item: item["path"])
    row_metadata_files: list[dict[str, Any]] = []
    if row_metadata_resources is not None:
        cache_path = Path(row_metadata_resources["cache_path"])
        for path in (
            row_metadata_resources["catalog_path"],
            cache_path,
            cache_path.with_suffix(".json"),
        ):
            row_metadata_files.append(_file_identity(path))
    payload = {
        "schema_version": TABLE_CACHE_SCHEMA_VERSION,
        "split_seed": int(config.get("split_seed", config.get("seed", 0))),
        "modalities": modalities,
        "train_fraction": data.get("train_fraction", 0.9),
        "block_split_fractions": data.get("block_split_fractions"),
        "block_size_degrees": data.get("block_size_degrees", 1.0),
        "test_rectangle": data.get("test_rectangle"),
        "row_metadata": config.get("model", {}).get("static_text", {}).get(
            "row_metadata"
        )
        if isinstance(config.get("model", {}).get("static_text"), dict)
        else None,
        "source_files": sources,
        "row_metadata_files": row_metadata_files,
    }
    # Omission must remain byte-for-byte compatible with caches created before
    # optional depth clipping existed. A configured clip is preprocessing and
    # therefore intentionally invalidates an unclipped cache.
    if "depth_normalization_clip" in data:
        payload["depth_normalization_clip"] = data["depth_normalization_clip"]
    return payload


def table_cache_signature(
    config: dict[str, Any],
    row_metadata_resources: dict[str, Any] | None,
) -> tuple[str, dict[str, Any]]:
    payload = table_cache_signature_payload(config, row_metadata_resources)
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest(), payload


def write_table_cache(
    path: str | Path,
    tables: list[ModalityTable],
    config: dict[str, Any],
    row_metadata_resources: dict[str, Any] | None,
) -> Path:
    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    signature, signature_payload = table_cache_signature(config, row_metadata_resources)
    payload = {
        "schema_version": TABLE_CACHE_SCHEMA_VERSION,
        "signature": signature,
        "signature_payload": signature_payload,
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


def _restore_referenced_array(identity, dtype, offset, shape, order):
    if _file_identity(identity['path']) != identity:
        raise ValueError(f"referenced table cache changed: {identity['path']}")
    return np.memmap(identity['path'], dtype=dtype, mode='r', offset=offset,
                     shape=shape, order=order)


class _ReferencedArray(np.memmap):
    def __reduce_ex__(self, protocol):
        if not (self.flags.c_contiguous or self.flags.f_contiguous):
            raise ValueError('referenced cache arrays must be contiguous')
        return (_restore_referenced_array,
                (_file_identity(self.filename), self.dtype, self.offset,
                 self.shape, 'F' if self.flags.f_contiguous else 'C'))


class _ReferencePickler(NumpyPickler):
    def save(self, obj):
        if type(obj) is np.memmap:
            # This subclass opts out of joblib's ndarray byte-copying path.
            if obj.filename is None:
                return super().save(np.asarray(obj))
            original = obj
            obj = original.view(_ReferencedArray)
            obj.filename = original.filename
            obj.offset = original.offset
        return super().save(obj)


def write_reference_table_cache(path, tables, config, row_metadata_resources):
    """Write a small cache referencing immutable arrays in an existing cache.

    The caller must validate that the tables have identical preprocessing and
    row-metadata IDs. Referenced files must remain available and unchanged.
    Loading uses the usual signature validation and verifies each backing file.
    """
    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    signature, details = table_cache_signature(config, row_metadata_resources)
    payload = dict(schema_version=TABLE_CACHE_SCHEMA_VERSION, signature=signature,
                   signature_payload=details, tables=tables)
    temporary = destination.with_name(f'.{destination.name}.tmp-{os.getpid()}')
    try:
        with temporary.open('wb') as stream:
            _ReferencePickler(stream, protocol=pickle.HIGHEST_PROTOCOL).dump(payload)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def load_table_cache(
    path: str | Path,
    config: dict[str, Any],
    row_metadata_resources: dict[str, Any] | None,
) -> list[ModalityTable]:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(
            f"table cache does not exist: {source}; build it with "
            f"`uv run python utils/build_table_cache.py --config <config>`"
        )
    ensure_table_cache_file_descriptor_limit()
    payload = joblib.load(source, mmap_mode="r")
    if (
        not isinstance(payload, dict)
        or payload.get("schema_version") != TABLE_CACHE_SCHEMA_VERSION
    ):
        raise ValueError(f"table cache schema is stale or invalid: {source}")
    expected_signature, expected_details = table_cache_signature(
        config, row_metadata_resources
    )
    signatures_match = payload.get("signature") == expected_signature
    cached_details = payload.get("signature_payload")
    runtime_fields_only = (
        isinstance(cached_details, dict)
        and _without_runtime_modality_fields(cached_details)
        == _without_runtime_modality_fields(expected_details)
    )
    row_catalog_extension_only = (
        isinstance(cached_details, dict)
        and row_metadata_resources is not None
        and normalized_table_cache_signature_for_catalog_extension(
            cached_details, row_metadata_resources["catalog_path"]
        )
        == normalized_table_cache_signature_for_catalog_extension(
            expected_details, row_metadata_resources["catalog_path"]
        )
    )
    if not signatures_match and not runtime_fields_only and not row_catalog_extension_only:
        raise ValueError(
            f"table cache is stale for the configured sources/settings: {source}; rebuild it"
        )
    tables = payload.get("tables")
    if not isinstance(tables, list) or not all(
        isinstance(table, ModalityTable) for table in tables
    ):
        raise ValueError(f"table cache contains invalid table objects: {source}")
    if len(tables) != len(config["data"]["modalities"]):
        raise ValueError(f"table cache modality count does not match config: {source}")
    for table, configured in zip(tables, config["data"]["modalities"], strict=True):
        for field, default in RUNTIME_MODALITY_DEFAULTS.items():
            value = configured.get(field, default)
            if field == "query_start_epoch":
                value = int(value)
            elif field == "adaptive_query_sampling":
                if not isinstance(value, bool):
                    raise ValueError(
                        f"{table.name}: adaptive_query_sampling must be true or false"
                    )
            elif field in {"loss_weight", "query_weight"}:
                value = float(value)
            elif field == "loss_mix" and value is not None:
                value = {
                    component: float(value.get(component, value.get(component.lower(), 0.0)))
                    for component in ("CE", "MAE", "MSE")
                }
            elif field == "context_points" and value is not None:
                value = tuple(value) if isinstance(value, list) else value
            elif field == "exclude_context_modalities":
                value = tuple(value)
            setattr(
                table.spec,
                field,
                value,
            )
    return tables


def materialize_rank_local_hot_arrays(tables: list[ModalityTable]) -> int:
    """Copy sampling-hot arrays once per rank; DataLoader workers inherit them.

    Keeping the full catalog mmap-backed removes redundant rank/worker storage,
    but concurrent random reads from the same file-backed pages can reduce
    training throughput. These arrays are the ones touched for every sampled
    item. A private contiguous copy per rank restores NUMA-local access while
    the larger cold representation remains shared by the node.
    """
    copied_bytes = 0
    for table in tables:
        for field in RANK_LOCAL_HOT_ARRAY_FIELDS:
            value = getattr(table, field, None)
            if isinstance(value, np.ndarray):
                copied = np.array(value, copy=True, order="C")
                setattr(table, field, copied)
                copied_bytes += copied.nbytes

        for field in ("random_indices_by_split", "block_indices_by_split"):
            values = getattr(table, field, None)
            if not isinstance(values, dict):
                continue
            copied_values = {
                split: np.array(rows, copy=True, order="C")
                for split, rows in values.items()
            }
            setattr(table, field, copied_values)
            copied_bytes += sum(rows.nbytes for rows in copied_values.values())

        if hasattr(table, "block_indices_by_split"):
            table.train_indices = table.block_indices_by_split["train"]
            table.val_indices = table.block_indices_by_split["val"]
            table.test_indices = table.block_indices_by_split["test"]
    return copied_bytes


def _arrays(value: Any) -> Iterable[np.ndarray]:
    if isinstance(value, np.ndarray):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _arrays(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _arrays(item)


def table_cache_array_summary(tables: list[ModalityTable]) -> dict[str, int]:
    seen: set[int] = set()
    array_bytes = 0
    mmap_bytes = 0
    array_count = 0
    mmap_count = 0
    for table in tables:
        for array in _arrays(table.__dict__):
            identity = id(array)
            if identity in seen:
                continue
            seen.add(identity)
            array_count += 1
            array_bytes += array.nbytes
            if isinstance(array, np.memmap):
                mmap_count += 1
                mmap_bytes += array.nbytes
    return {
        "array_count": array_count,
        "array_bytes": array_bytes,
        "mmap_count": mmap_count,
        "mmap_bytes": mmap_bytes,
    }
