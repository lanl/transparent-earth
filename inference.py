"""Load a trained run and predict at arbitrary coordinates. See INFERENCE.md."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import warnings

import numpy as np
import torch
import yaml

from modality_catalog import (
    _configured_modality_package_paths, _resolve_catalog_path, load_catalog,
    normalize_row_metadata_value, render_description,
)
from plotting.inference import TENPredictor
from train import build_train_dataset
from value_codecs import ContinuousBinCodec


@dataclass(frozen=True)
class Prediction:
    """Values retain the broadcast input shape; probabilities add a final class axis."""
    value: Any
    modality: str
    units: str | None
    outside_training_depth: Any
    used_query_metadata_fallback: bool
    probabilities: np.ndarray | None = None
    support: np.ndarray | None = None


class Predictor:
    """Callable, reusable inference state. Construct with :func:`load_predictor`."""

    def __init__(self, backend: TENPredictor, manifests=None):
        self.backend = backend
        self.config = backend.config
        self.dataset = backend.dataset
        self.model = backend.model
        self.device = backend.device
        self.config_path = backend.config_path
        self.modalities = backend.modalities
        resources = self.dataset.row_metadata_resources
        self.query_metadata_mode = resources["query_mode"] if resources else "static_fallback"
        self.context_splits = tuple(self.dataset.context_splits)
        self._manifests = manifests or {}
        self._depth_ranges = {}

    def _table(self, modality):
        if modality not in self.dataset.name_to_id:
            raise ValueError(f"Unknown modality {modality!r}. Inspect predict.modalities for valid names.")
        return self.dataset.tables[self.dataset.name_to_id[modality]]

    def depth_range(self, modality: str) -> dict[str, float | int]:
        """Global depth statistics over this modality's training rows, in meters."""
        table = self._table(modality)
        if modality not in self._depth_ranges:
            values = table.depth[table.train_indices]
            if not len(values):
                raise ValueError(f"{modality}: no training depths available")
            quantiles = np.quantile(values, [0, .01, .05, .5, .95, .99, 1])
            self._depth_ranges[modality] = dict(zip(
                ("min", "p01", "p05", "median", "p95", "p99", "max"),
                map(float, quantiles), strict=True,
            ), count=int(len(values)))
        return dict(self._depth_ranges[modality])

    def describe(self, modality: str) -> dict[str, Any]:
        table = self._table(modality)
        manifest = self._manifests.get(modality)
        return {
            "name": modality, "target_kind": table.spec.target_kind,
            "units": manifest["property"]["unit"] if manifest else None,
            "description": render_description(manifest) if manifest else None,
            "value_transform": manifest["property"]["value_transform"] if manifest else None,
            "depth_m": self.depth_range(modality),
            "depth_normalization_clip": table.depth_normalization_clip,
            "query_metadata_mode": self.query_metadata_mode,
            "metadata_fields": deepcopy(table.row_metadata_fields),
        }

    def metadata_options(self, modality: str, *, limit: int = 10) -> list[dict[str, str]]:
        """Show cached categorical combinations; numeric fields are supplied separately."""
        table = self._table(modality)
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        resources = self.dataset.row_metadata_resources
        fields = table.row_metadata_categorical_fields
        if resources is None or not fields:
            return []
        # Restrict to actual observation embeddings, excluding fallback/field descriptors.
        row_ids = set(np.unique(table.row_text_ids).tolist())
        options = []
        for key, embedding_id in resources["lookup"][modality].items():
            if embedding_id in row_ids:
                options.append(dict(zip((f["column"] for f in fields), key.split("\x1f"), strict=True)))
                if len(options) == limit:
                    break
        return options

    def _query_metadata(self, table, metadata, shape, allow_fallback):
        resources = self.dataset.row_metadata_resources
        if resources is None or self.query_metadata_mode == "static_fallback":
            if metadata is not None:
                raise ValueError("This run was trained with static query text; omit metadata.")
            return {}, False
        target_id = self.dataset.name_to_id[table.name]
        width = resources["numeric_field_ids"].shape[1]
        size = int(np.prod(shape)) if shape else 1
        fallback = resources["fallback_ids"][target_id]
        fields = table.row_metadata_fields
        if metadata is None:
            if fields and not allow_fallback:
                raise ValueError(
                    "This run was trained with recorded query metadata. Supply metadata using "
                    "predict.describe(modality)['metadata_fields'], or explicitly set "
                    "allow_missing_metadata=True (accuracy may decrease)."
                )
            if fields:
                warnings.warn("Using static query fallback for a metadata-trained run; accuracy may decrease.",
                              UserWarning, stacklevel=3)
            return {"query_row_text_ids": np.full(size, fallback, dtype=np.int64),
                    "query_row_numeric": np.full((size, width), np.nan, dtype=np.float32)}, bool(fields)
        if not isinstance(metadata, dict):
            raise ValueError("metadata must be a dictionary of field names to scalars or arrays.")
        expected = {f["column"] for f in fields}
        if set(metadata) != expected:
            raise ValueError(f"Metadata keys must be {sorted(expected)}; use None for an explicitly unknown field.")
        values = {key: np.broadcast_to(np.asarray(value, dtype=object), shape).reshape(-1)
                  for key, value in metadata.items()}
        ids = np.full(size, fallback, dtype=np.int64)
        categorical = table.row_metadata_categorical_fields
        if categorical:
            missing = resources["catalog"]["missing_value"]
            lookup = resources["lookup"][table.name]
            for i in range(size):
                key = "\x1f".join(normalize_row_metadata_value(values[f["column"]][i], missing)
                                    for f in categorical)
                if key not in lookup:
                    raise ValueError(f"Uncached categorical metadata combination {key!r} for {table.name}; "
                                     "this interface uses the run's existing embedding cache.")
                ids[i] = lookup[key]
        numeric = np.full((size, width), np.nan, dtype=np.float32)
        for j, field in enumerate(table.row_metadata_numeric_fields):
            column = field["column"]
            raw = np.asarray(values[column], dtype=np.float64)
            if np.isinf(raw).any():
                raise ValueError(f"Metadata {column} must be finite or None.")
            center, scale = table.row_numeric_normalization[column]
            numeric[:, j] = np.clip((raw - center) / scale, -8, 8)
        return {"query_row_text_ids": ids, "query_row_numeric": numeric}, False

    def __call__(self, *, lat, lon, depth_m, modality: str, metadata=None,
                 allow_missing_metadata: bool = False, batch_size: int = 256,
                 return_probabilities: bool = False, warn_depth: bool = True) -> Prediction:
        table = self._table(modality)
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        lat, lon, depth = np.broadcast_arrays(*(np.asarray(v, dtype=np.float64)
                                               for v in (lat, lon, depth_m)))
        shape = lat.shape
        if not lat.size or not all(np.isfinite(v).all() for v in (lat, lon, depth)):
            raise ValueError("Coordinates must be nonempty and finite.")
        if np.any(np.abs(lat) > 90) or np.any(np.abs(lon) > 180):
            raise ValueError("Latitude must be in [-90, 90] and longitude in [-180, 180] degrees.")
        query_metadata, fallback = self._query_metadata(table, metadata, shape, allow_missing_metadata)
        stats = self.depth_range(modality)
        outside = (depth < stats["min"]) | (depth > stats["max"])
        if warn_depth and outside.any():
            warnings.warn(f"{modality}: {int(outside.sum())} query depth(s) outside training range "
                          f"[{stats['min']:g}, {stats['max']:g}] m. Extrapolation may be unreliable; "
                          "inspect predict.depth_range(modality).", UserWarning, stacklevel=2)
        lat, lon, depth = (v.reshape(-1) for v in (lat, lon, depth))
        values, probabilities = [], []
        target_id = self.dataset.name_to_id[modality]
        context_names = [self.dataset.modality_names[i]
                         for i in self.dataset._allowed_context_modality_ids[target_id]]
        # Bound retained probability memory even when the caller only wants values.
        for start in range(0, len(lat), batch_size):
            stop = start + batch_size
            extra = {key: value[start:stop] for key, value in query_metadata.items()}
            result = self.backend.predict_points(
                modality, lat[start:stop], lon[start:stop], depth[start:stop],
                context_modalities=context_names, batch_size=batch_size, statistic="mean",
                use_recorded_context_metadata=self.dataset.row_metadata_resources is not None,
                **extra,
            )
            pmf = result.probabilities.astype(np.float32, copy=False)
            values.append(result.values)
            if return_probabilities:
                probabilities.append(pmf)
        value = np.concatenate(values).reshape(shape)
        manifest = self._manifests.get(modality)
        support = (table.codec.bin_centers if isinstance(table.codec, ContinuousBinCodec)
                   else np.asarray(table.codec.categories))
        return Prediction(
            value=value.item() if shape == () else value, modality=modality,
            units=manifest["property"]["unit"] if manifest else None,
            outside_training_depth=outside.item() if shape == () else outside,
            used_query_metadata_fallback=fallback,
            probabilities=np.concatenate(probabilities).reshape((*shape, len(support))) if probabilities else None,
            support=np.array(support, copy=True) if return_probabilities else None,
        )


def load_predictor(run_dir: str | Path, *, checkpoint: str = "best.pt", device: str = "auto",
                   context_splits: tuple[str, ...] | None = None) -> Predictor:
    """Load trusted weights and the original data/resources referenced by config.yaml."""
    run_dir = Path(run_dir).expanduser().resolve()
    config_path = run_dir / "config.yaml"
    config = yaml.safe_load(config_path.read_text())
    checkpoint_path = run_dir / checkpoint
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}. Set checkpoint= explicitly.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else torch.device(device)
    inference_config = deepcopy(config)
    data_cfg = inference_config["data"]
    if context_splits is not None:
        if not context_splits or not set(context_splits) <= {"train", "val", "test"}:
            raise ValueError("context_splits must contain train, val, and/or test")
        data_cfg["train_context_splits"] = list(context_splits)
    # No training augmentation or external index service is needed for prediction.
    data_cfg.update(modality_drop_prob=0.0, target_modality_drop_prob=0.0,
                    spatial_index={"backend": "in_process_kdtree"}, query_row_sampling="with_replacement")
    dataset = build_train_dataset(inference_config, config_path=config_path, diagnostics=False,
                                 use_table_cache=False, use_h3_context_cache=False,
                                 prebuild_context_trees=False)
    backend = TENPredictor(checkpoint_path, config=config_path, device=device,
                           dataset=dataset, diagnostics=False, prebuild_context_trees=False,
                           spatial_index_backend="in_process_kdtree")
    text_cfg = config["model"].get("static_text")
    catalog_cfg = text_cfg if isinstance(text_cfg, dict) else {}
    catalog_path = _resolve_catalog_path(catalog_cfg.get("catalog", "modality_catalog"), config_path)
    manifests = {}
    if (catalog_path / "manifests").is_dir():
        manifests = {m["id"]: m for m in load_catalog(catalog_path,
                     modality_packages=_configured_modality_package_paths(catalog_cfg, config_path))}
    return Predictor(backend, manifests)
