from __future__ import annotations

import hashlib

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
from scipy.spatial import KDTree
import torch

from global_context import GlobalRowPool
from data import (
    MultimodalDataset,
    _lat_lon_depth_to_ecef,
    context_point_limits,
    encode_context_values,
    select_context_indices,
    standardized_depth,
)
from inference_runtime import (
    build_inference_model, predict_pmf, decode_values, configure_cuda_memory_from_environment,
    interpolated_quantile as _interpolated_quantile,
)
from modality_catalog import load_configured_row_metadata
from spatial_index_service import SUPPORTED_BACKENDS, normalize_spatial_index_config, context_index_key
from train import (
    adapt_checkpoint_state_dict_for_appended_modalities,
    load_config,
)
from value_codecs import CategoricalCodec, ContinuousBinCodec

from .locations import Location
from .profiles import ProfileResult


@dataclass(frozen=True)
class PredictionResult:
    values: np.ndarray
    probabilities: np.ndarray
    lower: np.ndarray | None = None
    upper: np.ndarray | None = None


@dataclass
class ContextObservationOverride:
    """Evaluator-provided observations replacing one modality's context table.

    This is intentionally an inference-only facility.  It lets a benchmark
    reproduce an external model's context protocol without changing the
    training table, its fitted codec, or the checkpoint being evaluated.
    """

    latitudes: np.ndarray
    longitudes: np.ndarray
    depths_m: np.ndarray
    values: np.ndarray
    k: int
    exclude_exact_query: bool = True
    model_depths_m: np.ndarray | None = None
    selection_mode: str = "standard"
    row_text_ids: np.ndarray | int | None = None
    row_numeric_metadata: np.ndarray | None = None

    def __post_init__(self) -> None:
        arrays = np.broadcast_arrays(
            np.asarray(self.latitudes, dtype=np.float64),
            np.asarray(self.longitudes, dtype=np.float64),
            np.asarray(self.depths_m, dtype=np.float64),
            np.asarray(self.values),
        )
        source_shape = arrays[2].shape
        self.latitudes = np.asarray(arrays[0], dtype=np.float64).ravel()
        self.longitudes = np.asarray(arrays[1], dtype=np.float64).ravel()
        self.depths_m = np.asarray(arrays[2], dtype=np.float64).ravel()
        self.values = np.asarray(arrays[3]).ravel()
        if self.row_text_ids is not None:
            self.row_text_ids = np.broadcast_to(
                np.asarray(self.row_text_ids, dtype=np.int64), source_shape
            ).ravel().copy()
        if self.row_numeric_metadata is not None:
            numeric = np.asarray(self.row_numeric_metadata, dtype=np.float32)
            if numeric.ndim != 2 or numeric.shape[0] != len(self.values):
                raise ValueError(
                    "override row numeric metadata must have shape [observations, fields]"
                )
            self.row_numeric_metadata = numeric
        if self.model_depths_m is None:
            self.model_depths_m = self.depths_m.copy()
        else:
            self.model_depths_m = np.broadcast_to(
                np.asarray(self.model_depths_m, dtype=np.float64),
                source_shape,
            ).ravel().copy()
        if self.k < 0:
            raise ValueError("context override k must be nonnegative")
        if len(self.values) <= self.k:
            raise ValueError(
                "context override needs more observations than requested neighbors"
            )
        if not np.all(np.isfinite(self.latitudes)):
            raise ValueError("context override latitudes must be finite")
        if not np.all(np.isfinite(self.longitudes)):
            raise ValueError("context override longitudes must be finite")
        if not np.all(np.isfinite(self.depths_m)):
            raise ValueError("context override depths must be finite")
        if not np.all(np.isfinite(self.model_depths_m)):
            raise ValueError("context override model depths must be finite")
        if not np.all((-90.0 <= self.latitudes) & (self.latitudes <= 90.0)):
            raise ValueError("context override latitudes must be in [-90, 90]")
        if not np.all((-180.0 <= self.longitudes) & (self.longitudes <= 180.0)):
            raise ValueError("context override longitudes must be in [-180, 180]")
        if self.selection_mode not in {"standard", "sandro_scalar_closest"}:
            raise ValueError(f"unknown context override selection mode: {self.selection_mode}")
        if self.selection_mode == "sandro_scalar_closest":
            # Sandro builds its observation tree vectorially from coordinates
            # already rounded to float32.  Its QueryDataset instead converts
            # each rounded coordinate to a Python float and applies the ECEF
            # transform scalarly.  Reproducing both paths matters: the two
            # float32 ECEF vectors can differ by about a metre.
            lat = np.radians(self.latitudes.astype(np.float32))
            lon = np.radians(self.longitudes.astype(np.float32))
            radius = np.float32(6_371_000.0) - self.depths_m.astype(np.float32)
            self.ecef = np.stack(
                [
                    radius * np.cos(lat) * np.cos(lon),
                    radius * np.cos(lat) * np.sin(lon),
                    radius * np.sin(lat),
                ],
                axis=1,
            ).astype(np.float32)
        else:
            self.ecef = _lat_lon_depth_to_ecef(
                self.latitudes, self.longitudes, self.depths_m
            ).astype(np.float32)
        self.tree = KDTree(self.ecef)

    def nearest_indices(
        self,
        query_ecef: np.ndarray,
        *,
        query_latitudes: np.ndarray | None = None,
        query_longitudes: np.ndarray | None = None,
        query_depths_m: np.ndarray | None = None,
        workers: int = 1,
    ) -> list[np.ndarray]:
        """Match Sandro's closest selector, including exact-row exclusion."""
        if self.selection_mode == "sandro_scalar_closest":
            if any(
                value is None
                for value in (query_latitudes, query_longitudes, query_depths_m)
            ):
                raise ValueError("Sandro selection mode requires raw query coordinates")
            scalar_queries = []
            for lat, lon, depth in zip(
                np.asarray(query_latitudes, dtype=np.float32),
                np.asarray(query_longitudes, dtype=np.float32),
                np.asarray(query_depths_m, dtype=np.float32),
                strict=True,
            ):
                lat_rad = np.radians(float(lat))
                lon_rad = np.radians(float(lon))
                radius = 6_371_000.0 - float(depth)
                scalar_queries.append(
                    [
                        radius * np.cos(lat_rad) * np.cos(lon_rad),
                        radius * np.cos(lat_rad) * np.sin(lon_rad),
                        radius * np.sin(lat_rad),
                    ]
                )
            query_ecef = np.asarray(scalar_queries, dtype=np.float32)
        query_k = min(len(self.values), self.k + 1)
        distances, indices = self.tree.query(
            np.asarray(query_ecef, dtype=np.float32), k=query_k, workers=workers
        )
        distances = np.asarray(distances, dtype=np.float64)
        indices = np.asarray(indices, dtype=np.int64)
        if distances.ndim == 1:
            distances = distances[None, :] if len(query_ecef) == 1 else distances[:, None]
            indices = indices[None, :] if len(query_ecef) == 1 else indices[:, None]
        selected = []
        for row_distances, row_indices in zip(distances, indices, strict=True):
            start = (
                1
                if self.exclude_exact_query and float(row_distances[0]) < 1e-8
                else 0
            )
            rows = np.asarray(row_indices[start : start + self.k], dtype=np.int64)
            if len(rows) != self.k:
                raise ValueError(
                    f"context override returned {len(rows)} neighbors; expected {self.k}"
                )
            selected.append(rows)
        return selected


class PredictionCancelled(RuntimeError):
    """Raised when an interactive prediction has been superseded."""


def exceedance_probability(
    pmf: np.ndarray,
    codec: ContinuousBinCodec,
    threshold: float,
) -> np.ndarray:
    """Return P(value > threshold), assuming uniform density within each bin."""
    pmf = np.asarray(pmf, dtype=np.float64)
    edges = codec.bin_edges.astype(np.float64) * codec.value_std + codec.value_mean
    if threshold < edges[0]:
        return np.ones(pmf.shape[:-1], dtype=np.float64)
    if threshold >= edges[-1]:
        return np.zeros(pmf.shape[:-1], dtype=np.float64)

    bin_index = int(np.searchsorted(edges, threshold, side="right") - 1)
    full_bins = pmf[..., bin_index + 1 :].sum(axis=-1)
    bin_width = edges[bin_index + 1] - edges[bin_index]
    fraction_above = (edges[bin_index + 1] - threshold) / bin_width
    return full_bins + pmf[..., bin_index] * fraction_above


@dataclass(frozen=True)
class _TableWithCodec:
    base: object
    codec: ContinuousBinCodec | CategoricalCodec

    def __getattr__(self, name: str):
        return getattr(self.base, name)


def _physical_bin_edges(codec: ContinuousBinCodec) -> np.ndarray:
    return codec.bin_edges.astype(np.float64) * float(codec.value_std) + float(codec.value_mean)


def _common_continuous_codec(name: str, codecs: Sequence[ContinuousBinCodec]) -> ContinuousBinCodec:
    edges = np.unique(np.concatenate([_physical_bin_edges(codec) for codec in codecs]))
    if edges.size < 2:
        raise ValueError(f"{name}: cannot build common ensemble codec from collapsed edges")
    if not np.all(np.diff(edges) > 0.0):
        raise ValueError(f"{name}: common ensemble codec edges are not strictly increasing")
    return ContinuousBinCodec(name=name, bin_edges=edges, value_mean=0.0, value_std=1.0)


def _rebin_uniform_pmf(
    pmf: np.ndarray,
    source_edges: np.ndarray,
    target_edges: np.ndarray,
) -> np.ndarray:
    """Rebin a PMF between physical bin grids, assuming uniform density in bins."""
    pmf = np.asarray(pmf, dtype=np.float64)
    source_edges = np.asarray(source_edges, dtype=np.float64)
    target_edges = np.asarray(target_edges, dtype=np.float64)
    if pmf.shape[-1] != source_edges.size - 1:
        raise ValueError("pmf last dimension must match source bin count")
    if source_edges[0] < target_edges[0] or source_edges[-1] > target_edges[-1]:
        raise ValueError("target edges must cover source edges")

    flat = pmf.reshape((-1, pmf.shape[-1]))
    rebinned = np.zeros((flat.shape[0], target_edges.size - 1), dtype=np.float64)
    for source_idx, (lower, upper) in enumerate(zip(source_edges[:-1], source_edges[1:])):
        width = upper - lower
        if width <= 0.0:
            raise ValueError("source edges must be strictly increasing")
        start = int(np.searchsorted(target_edges, lower, side="left"))
        stop = int(np.searchsorted(target_edges, upper, side="left"))
        if stop <= start:
            continue
        weights = np.diff(target_edges[start : stop + 1]) / width
        rebinned[:, start:stop] += flat[:, source_idx : source_idx + 1] * weights
    return rebinned.reshape(pmf.shape[:-1] + (target_edges.size - 1,))


def _prediction_result_from_pmf(
    table,
    pmf: np.ndarray,
    *,
    interval: float,
    shape: tuple[int, ...],
    statistic: str = "median",
) -> PredictionResult:
    values = decode_values(table, pmf, statistic=statistic)
    probability_array = np.asarray(pmf, dtype=np.float64).reshape(shape + (-1,))
    if isinstance(table.codec, ContinuousBinCodec):
        alpha = (1.0 - interval) / 2.0
        return PredictionResult(
            np.asarray(values).reshape(shape),
            probability_array,
            _interpolated_quantile(pmf, table.codec, alpha).reshape(shape),
            _interpolated_quantile(pmf, table.codec, 1.0 - alpha).reshape(shape),
        )
    if isinstance(table.codec, CategoricalCodec):
        return PredictionResult(
            np.asarray(values, dtype=object).reshape(shape),
            probability_array,
        )
    raise TypeError(f"unsupported codec for {table.name!r}: {type(table.codec).__name__}")


def _codecs_are_compatible(left, right) -> bool:
    if type(left) is not type(right):
        return False
    if isinstance(left, ContinuousBinCodec):
        return (
            np.array_equal(left.bin_edges, right.bin_edges)
            and float(left.value_mean) == float(right.value_mean)
            and float(left.value_std) == float(right.value_std)
        )
    if isinstance(left, CategoricalCodec):
        return left.categories == right.categories
    return False


class TENPredictor:
    """Load one trained run and predict arbitrary latitude/longitude/depth points.

    An optional prepared dataset owns its split, context, and preprocessing
    settings. The Python facade uses this to retain its training-context policy.
    """

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        config: str | Path | None = None,
        device: str | torch.device | None = None,
        context_splits: Sequence[str] | None = None,
        preloaded_tables: Sequence[object] | None = None,
        row_metadata_resources: dict | None = None,
        diagnostics: bool = True,
        prebuild_context_trees: bool = True,
        spatial_index_backend: str | None = None,
        dataset: MultimodalDataset | None = None,
    ):
        self.checkpoint_path = Path(checkpoint).resolve()
        self.config_path = Path(config).resolve() if config else self.checkpoint_path.with_name("config.yaml")
        self.config = load_config(self.config_path)

        # Cached tables have already been signature-validated against the
        # configured source paths. Rewriting those paths to absolute strings
        # would make otherwise identical ModalitySpec objects compare unequal.
        if preloaded_tables is None and dataset is None:
            self._resolve_data_paths()
        data_cfg = self.config["data"]
        configured_spatial_index_backend = normalize_spatial_index_config(data_cfg)[
            "backend"
        ]
        if spatial_index_backend is None:
            spatial_index_backend = configured_spatial_index_backend
        elif spatial_index_backend not in SUPPORTED_BACKENDS:
            raise ValueError(
                f"spatial_index_backend must be one of {SUPPORTED_BACKENDS}"
            )
        split_seed = int(self.config.get("split_seed", self.config.get("seed", 0)))
        query_split = str(self.config.get("eval", {}).get("query_split", "val"))
        if row_metadata_resources is None and dataset is None:
            row_metadata_resources = load_configured_row_metadata(
                self.config["model"],
                data_cfg["modalities"],
                config_path=self.config_path,
            )
        if dataset is None:
            self.dataset = MultimodalDataset(
                modality_specs=data_cfg["modalities"],
                split=query_split,
                samples_per_epoch=1,
                context_points=(
                    int(data_cfg["context_points"])
                    if data_cfg.get("context_points") is not None
                    else None
                ),
                context_points_per_modality=data_cfg.get("context_points_per_modality"),
                target_context_points=data_cfg.get("target_context_points"),
                train_fraction=float(data_cfg.get("train_fraction", 0.9)),
                split_kind="block",
                context_splits=list(context_splits or ["train", query_split]),
                block_split_fractions=data_cfg.get("block_split_fractions"),
                block_size_degrees=data_cfg.get("block_size_degrees", 1.0),
                test_rectangle=data_cfg.get("test_rectangle"),
                modality_drop_prob=0.0,
                local_context_pool_multiplier=1,
                local_context_selection_probs=data_cfg.get("local_context_selection_probs"),
                target_local_context_selection_probs=data_cfg.get("target_local_context_selection_probs"),
                always_global_context=data_cfg.get("always_global_context", False),
                random_global_context_prob=0.0,
                row_metadata_resources=row_metadata_resources,
                seed=split_seed,
                split_seed=split_seed,
                preloaded_tables=(
                    list(preloaded_tables) if preloaded_tables is not None else None
                ),
                diagnostics=diagnostics,
                target_context_groups=data_cfg.get("target_context_groups"),
                depth_normalization_clip=data_cfg.get("depth_normalization_clip"),
                prebuild_context_trees=prebuild_context_trees,
                spatial_index_backend=spatial_index_backend,
            )
        else:
            self.dataset = dataset
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        configure_cuda_memory_from_environment(self.device)
        self.model = build_inference_model(self.config, self.dataset, self.config_path, self.device)
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        state = checkpoint
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state = checkpoint["model_state_dict"]
        if all(key.startswith("module.") for key in state):
            state = {key.removeprefix("module."): value for key, value in state.items()}
        if bool(
            self.config.get("training", {}).get(
                "init_checkpoint_allow_appended_modalities", False
            )
        ):
            state = adapt_checkpoint_state_dict_for_appended_modalities(
                self.model,
                state,
                checkpoint_config=(
                    checkpoint.get("config")
                    if isinstance(checkpoint, dict)
                    else None
                ),
                current_modality_names=self.dataset.modality_names,
            )
        self.model.load_state_dict(state)
        self.model.eval()

    def _resolve_data_paths(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        for modality in self.config["data"]["modalities"]:
            path = Path(modality["path"]).expanduser()
            if path.is_absolute() and path.exists():
                continue
            candidates = [
                Path.cwd() / path,
                project_root / path,
                self.config_path.parent / path,
            ]
            for candidate in candidates:
                if candidate.exists():
                    modality["path"] = str(candidate.resolve())
                    break

    @property
    def modalities(self) -> tuple[str, ...]:
        return tuple(self.dataset.modality_names)

    def _table(self, modality: str):
        if modality not in self.dataset.name_to_id:
            raise ValueError(f"unknown modality {modality!r}; choose from {self.modalities}")
        return self.dataset.tables[self.dataset.name_to_id[modality]]

    def _context_modality_ids(self, modalities: Sequence[str] | None) -> list[int]:
        names = self.modalities if modalities is None else tuple(dict.fromkeys(modalities))
        unknown = sorted(set(names) - set(self.modalities))
        if unknown:
            raise ValueError(f"unknown context modalities: {unknown}")
        if not names:
            raise ValueError("at least one context modality is required")
        return [self.dataset.name_to_id[name] for name in names]

    def _uses_all_predictor_splits(self, table, target_id: int | None) -> bool:
        policy = self.config.get('inference', {}).get('context_policy', 'shared_splits')
        if policy not in {'shared_splits', 'target_holdout'}:
            raise ValueError(f'Unknown inference context policy: {policy}')
        if policy == 'target_holdout' and 'test' in self.dataset.context_splits:
            raise ValueError('target_holdout requires test targets to be excluded from context_splits')
        return (policy == 'target_holdout' and target_id is not None
                and self.dataset.name_to_id[table.name] != target_id)

    def _context_rows(self, table, target_id: int | None = None) -> np.ndarray:
        if self._uses_all_predictor_splits(table, target_id):
            return table.rows_for_splits(['train', 'val', 'test'], self.dataset.context_split_kind)
        return self.dataset._context_rows(table)

    def _nearest_context_rows(self, table, target_id, query_ecef, candidates, k):
        client = getattr(self.dataset, '_spatial_index_client', None)
        if client is None:
            return table.nearest_rows_to_points(query_ecef, candidate_rows=candidates, k=k)
        if self._uses_all_predictor_splits(table, target_id):
            key = context_index_key(self.dataset.context_split_kind, ('train', 'val', 'test'))
            [(_, rows)] = client.query_many([(table.name, key, query_ecef, k)], include_distances=False)
            return rows
        return self.dataset._query_context_rows_to_points(self.dataset.name_to_id[table.name], query_ecef, k)

    def _build_context(
        self,
        latitudes: np.ndarray,
        longitudes: np.ndarray,
        depths_m: np.ndarray,
        target_table,
        context_modality_ids: list[int],
        context_overrides: Mapping[int, ContextObservationOverride] | None = None,
        context_lookup_depths_m: np.ndarray | None = None,
        *,
        return_row_metadata: bool = False,
        query_row_text_ids: np.ndarray | None = None,
        query_row_numeric_values: np.ndarray | None = None,
        context_query_workers: int = 1,
    ) -> tuple[np.ndarray, ...]:
        context_overrides = dict(context_overrides or {})
        count = len(latitudes)
        context_points = self.dataset.context_points
        x_all = np.zeros((count, context_points, self.dataset.n_features), dtype=np.float32)
        context_dtype = np.float32 if self.dataset.uses_two_hot_context else np.int64
        y_all = np.full((count, context_points), -1, dtype=context_dtype)
        q_all = np.zeros((count, self.dataset.n_features), dtype=np.float32)
        metadata = getattr(self.dataset, "row_metadata_resources", None)
        row_text_all = None
        row_numeric_all = None
        query_row_text = None
        query_row_numeric = None
        if return_row_metadata and metadata is not None:
            numeric_width = int(metadata["numeric_field_ids"].shape[1])
            row_text_all = np.full((count, context_points), -1, dtype=np.int64)
            row_numeric_all = np.full(
                (count, context_points, numeric_width), np.nan, dtype=np.float32
            )
            query_row_text = np.full(
                count, int(metadata["fallback_ids"][self.dataset.name_to_id[target_table.name]]),
                dtype=np.int64,
            )
            query_row_numeric = np.full(
                (count, numeric_width), np.nan, dtype=np.float32
            )
            if query_row_text_ids is not None:
                query_row_text = np.broadcast_to(
                    np.asarray(query_row_text_ids, dtype=np.int64), (count,)
                ).copy()
        if query_row_numeric_values is not None:
            if query_row_numeric is None:
                raise ValueError("Numeric query metadata requires recorded context metadata resources")
            query_row_numeric[:] = np.asarray(query_row_numeric_values, dtype=np.float32)
        if context_lookup_depths_m is None:
            context_lookup_depths_m = depths_m
        query_ecef = _lat_lon_depth_to_ecef(
            latitudes, longitudes, context_lookup_depths_m
        )
        target_id = self.dataset.name_to_id[target_table.name]
        group_keys_for_coordinates = getattr(
            self.dataset,
            "target_context_group_keys_for_coordinates",
            None,
        )
        query_target_group_keys = (
            None
            if group_keys_for_coordinates is None
            else group_keys_for_coordinates(target_id, latitudes, longitudes)
        )
        point_limits = context_point_limits(
            context_points,
            self.dataset.target_context_points,
            target_id,
            context_modality_ids,
            self.dataset.context_points_per_modality,
            getattr(self.dataset, "context_points_by_modality", None),
        )
        for modality_id, override in context_overrides.items():
            if modality_id in point_limits:
                point_limits[modality_id] = override.k
        selected_target_context_points = (
            point_limits.get(target_id)
            if self.dataset.target_context_points is not None and target_id in point_limits
            else None
        )

        def global_rows(modality_id, override, point_limit):
            table = self.dataset.tables[modality_id]
            if override is None:
                splits = (("train", "val", "test") if self._uses_all_predictor_splits(table, target_id)
                          else self.dataset.context_splits)
                pool = self.dataset.global_row_pool(table, splits)
            else:
                pool = GlobalRowPool([range(len(override.values))])
            # Key draws by query and modality so batch size, threads and GPU sharding
            # cannot change a prediction's context.
            prefix = np.asarray([self.config.get("seed", 0), target_id, modality_id], dtype="<i8").tobytes()
            selections = []
            for i, point in enumerate(query_ecef):
                key = hashlib.blake2b(prefix + point.astype("<f8").tobytes(), digest_size=8).digest()
                rng = np.random.default_rng(int.from_bytes(key, "little"))
                if override is not None and override.exclude_exact_query:
                    def eligible(rows):
                        return ((override.latitudes[rows] != latitudes[i]) |
                                (override.longitudes[rows] != longitudes[i]) |
                                (override.depths_m[rows] != context_lookup_depths_m[i]))
                    rows = pool.filtered_sample(rng, point_limit, eligible)
                elif override is None and modality_id == target_id and query_target_group_keys is not None:
                    groups = self.dataset._target_context_group_keys[modality_id]
                    rows = pool.filtered_sample(rng, point_limit, lambda r: groups[r] != query_target_group_keys[i])
                else:
                    rows = pool.sample(rng, min(point_limit, pool.size))
                selections.append(rows)
            return selections

        def select_nearest(
            modality_id: int,
        ) -> tuple[int, list[np.ndarray]]:
            point_limit = point_limits[modality_id]
            if point_limit == 0:
                return modality_id, [
                    np.asarray([], dtype=np.int64) for _ in range(count)
                ]
            override = context_overrides.get(modality_id)
            if self.config["data"].get("always_global_context", False):
                return modality_id, global_rows(modality_id, override, point_limit)
            if override is not None:
                return modality_id, override.nearest_indices(
                    query_ecef,
                    query_latitudes=latitudes,
                    query_longitudes=longitudes,
                    query_depths_m=context_lookup_depths_m,
                )
            table = self.dataset.tables[modality_id]
            candidates = self._context_rows(table, target_id)
            if candidates.size == 0:
                return modality_id, [
                    np.asarray([], dtype=np.int64) for _ in range(count)
                ]
            k = min(point_limit, len(candidates))
            if (
                modality_id == target_id
                and query_target_group_keys is not None
            ):
                return modality_id, (
                    self.dataset.nearest_rows_excluding_target_groups(
                        modality_id=modality_id,
                        ecef_points=query_ecef,
                        candidate_rows=candidates,
                        point_limit=k,
                        query_group_keys=query_target_group_keys,
                    )
                )
            rows = self._nearest_context_rows(table, target_id, query_ecef, candidates, k)
            return modality_id, [row for row in rows]

        if context_query_workers == 1:
            nearest_items = map(select_nearest, context_modality_ids)
            nearest_by_modality = dict(nearest_items)
        else:
            with ThreadPoolExecutor(max_workers=context_query_workers) as query_executor:
                nearest_by_modality = dict(
                    query_executor.map(select_nearest, context_modality_ids)
                )

        # Evaluation normally assigns a fixed number of observations to each
        # modality and fits them all within the model's context capacity. Build
        # that common case in whole-batch arrays instead of looping over every
        # query/modality pair in Python. The fallback below retains the exact
        # capacity-selection behavior for variable-length or overflowing input.
        uniform_counts: dict[int, int] = {}
        fixed_width = True
        for modality_id in context_modality_ids:
            selections = nearest_by_modality[modality_id]
            width = len(selections[0]) if selections else 0
            uniform_counts[modality_id] = width
            if any(len(rows) != width for rows in selections[1:]):
                fixed_width = False
                break
        fixed_total = sum(uniform_counts.values())
        if fixed_width and fixed_total <= context_points:
            cursor = 0
            for modality_id in context_modality_ids:
                width = uniform_counts[modality_id]
                if width == 0:
                    continue
                stop = cursor + width
                table = self.dataset.tables[modality_id]
                rows = np.stack(nearest_by_modality[modality_id], axis=0)
                override = context_overrides.get(modality_id)
                task_features = np.broadcast_to(
                    table.task_vector,
                    (count, width, len(table.task_vector)),
                )
                if override is None:
                    base_features = table.base_features[rows]
                    y = encode_context_values(
                        table,
                        rows,
                        uses_two_hot_context=self.dataset.uses_two_hot_context,
                    )
                    if row_text_all is not None:
                        if table.row_text_ids is None or table.row_numeric_metadata is None:
                            raise ValueError(
                                f"recorded row metadata unavailable for {table.name}"
                            )
                        row_text_all[:, cursor:stop] = table.row_text_ids[rows]
                        recorded = table.row_numeric_metadata[rows]
                        row_numeric_all[
                            :, cursor:stop, : recorded.shape[-1]
                        ] = recorded
                else:
                    depth_norm = (
                        override.model_depths_m[rows] - table.depth_mean
                    ) / table.depth_std
                    if table.depth_normalization_clip is not None:
                        depth_norm = np.clip(
                            depth_norm,
                            -float(table.depth_normalization_clip),
                            float(table.depth_normalization_clip),
                        )
                    base_features = np.stack(
                        [
                            depth_norm,
                            np.deg2rad(override.latitudes[rows]),
                            np.deg2rad(override.longitudes[rows]),
                        ],
                        axis=-1,
                    ).astype(np.float32)
                    if table.spec.context_encoding == "two_hot":
                        y = table.codec.encode_two_hot(
                            override.values[rows],
                            periodic_period=table.spec.periodic_period,
                        )
                    else:
                        override_values = override.values[rows]
                        y = table.codec.encode(override_values.reshape(-1)).reshape(
                            override_values.shape
                        )
                    if self.dataset.uses_two_hot_context:
                        y = y.astype(np.float32, copy=False)
                    if row_text_all is not None:
                        fallback = int(metadata["fallback_ids"][modality_id])
                        row_text_all[:, cursor:stop] = (
                            fallback
                            if override.row_text_ids is None
                            else override.row_text_ids[rows]
                        )
                        if override.row_numeric_metadata is not None:
                            recorded = override.row_numeric_metadata[rows]
                            row_numeric_all[
                                :, cursor:stop, : recorded.shape[-1]
                            ] = recorded
                x_all[:, cursor:stop] = np.concatenate(
                    [base_features, task_features], axis=-1
                )
                y_all[:, cursor:stop] = y
                cursor = stop

            query_base = np.column_stack(
                [
                    standardized_depth(depths_m, target_table.depth_mean, target_table.depth_std,
                                       getattr(target_table, "depth_normalization_clip", None)),
                    np.deg2rad(latitudes),
                    np.deg2rad(longitudes),
                ]
            ).astype(np.float32)
            q_all[:] = np.concatenate(
                [
                    query_base,
                    np.broadcast_to(
                        target_table.task_vector,
                        (count, len(target_table.task_vector)),
                    ),
                ],
                axis=1,
            )
            if return_row_metadata:
                return (
                    x_all,
                    y_all,
                    q_all,
                    row_text_all,
                    query_row_text,
                    row_numeric_all,
                    query_row_numeric,
                )
            return x_all, y_all, q_all

        for item in range(count):
            x_parts = []
            y_parts = []
            modality_parts = []
            override_parts = []
            row_text_parts = []
            row_numeric_parts = []
            for modality_id in context_modality_ids:
                table = self.dataset.tables[modality_id]
                rows = nearest_by_modality[modality_id][item]
                if rows.size == 0:
                    continue
                task_features = np.broadcast_to(
                    table.task_vector,
                    (len(rows), len(table.task_vector)),
                )
                override = context_overrides.get(modality_id)
                if override is None:
                    base_features = table.base_features[rows]
                    y = encode_context_values(
                        table,
                        rows,
                        uses_two_hot_context=self.dataset.uses_two_hot_context,
                    )
                    if row_text_all is not None:
                        if table.row_text_ids is None or table.row_numeric_metadata is None:
                            raise ValueError(
                                f"recorded row metadata unavailable for {table.name}"
                            )
                        row_text_parts.append(table.row_text_ids[rows])
                        numeric = np.full(
                            (len(rows), row_numeric_all.shape[-1]),
                            np.nan,
                            dtype=np.float32,
                        )
                        recorded = table.row_numeric_metadata[rows]
                        numeric[:, : recorded.shape[1]] = recorded
                        row_numeric_parts.append(numeric)
                else:
                    depth_norm = (
                        override.model_depths_m[rows] - table.depth_mean
                    ) / table.depth_std
                    if table.depth_normalization_clip is not None:
                        depth_norm = np.clip(
                            depth_norm,
                            -float(table.depth_normalization_clip),
                            float(table.depth_normalization_clip),
                        )
                    base_features = np.column_stack(
                        [
                            depth_norm,
                            np.deg2rad(override.latitudes[rows]),
                            np.deg2rad(override.longitudes[rows]),
                        ]
                    ).astype(np.float32)
                    if table.spec.context_encoding == "two_hot":
                        y = table.codec.encode_two_hot(
                            override.values[rows],
                            periodic_period=table.spec.periodic_period,
                        )
                    else:
                        y = table.codec.encode(override.values[rows])
                    if self.dataset.uses_two_hot_context:
                        y = y.astype(np.float32, copy=False)
                    if row_text_all is not None:
                        fallback = int(metadata["fallback_ids"][modality_id])
                        row_text_parts.append(
                            np.full(len(rows), fallback, dtype=np.int64)
                            if override.row_text_ids is None
                            else override.row_text_ids[rows]
                        )
                        numeric = np.full(
                            (len(rows), row_numeric_all.shape[-1]),
                            np.nan,
                            dtype=np.float32,
                        )
                        if override.row_numeric_metadata is not None:
                            recorded = override.row_numeric_metadata[rows]
                            numeric[:, : recorded.shape[1]] = recorded
                        row_numeric_parts.append(numeric)
                x_parts.append(
                    np.concatenate([base_features, task_features], axis=1)
                )
                y_parts.append(y)
                modality_parts.append(np.full(len(rows), modality_id, dtype=np.int64))
                override_parts.append(
                    np.full(len(rows), override is not None, dtype=np.bool_)
                )

            if x_parts:
                x_context = np.concatenate(x_parts)
                y_context = np.concatenate(y_parts)
                context_ids = np.concatenate(modality_parts)
                is_override = np.concatenate(override_parts)
                if row_text_all is not None:
                    row_text = np.concatenate(row_text_parts)
                    row_numeric = np.concatenate(row_numeric_parts)
                if len(x_context) > context_points:
                    seed = np.random.SeedSequence(
                        [
                            self.dataset.seed,
                            self.dataset.name_to_id[target_table.name],
                            int(np.round((latitudes[item] + 90.0) * 1_000_000)),
                            int(np.round((longitudes[item] + 180.0) * 1_000_000)),
                            int(np.round(context_lookup_depths_m[item])) % (2**32),
                            *context_modality_ids,
                        ]
                    )
                    rng = np.random.default_rng(seed)
                    protected = np.flatnonzero(is_override)
                    if selected_target_context_points is not None:
                        protected = np.union1d(
                            protected,
                            np.flatnonzero(context_ids == target_id),
                        )
                    if len(protected) > context_points:
                        raise ValueError(
                            "context overrides and protected target observations "
                            "exceed the model context capacity"
                        )
                    if len(protected):
                        eligible = np.setdiff1d(
                            np.arange(len(x_context)), protected, assume_unique=True
                        )
                        remaining = context_points - len(protected)
                        selected = np.sort(
                            np.concatenate(
                                [
                                    protected,
                                    rng.choice(eligible, size=remaining, replace=False),
                                ]
                            )
                        )
                    else:
                        selected = select_context_indices(
                            context_ids,
                            context_points,
                            selected_target_context_points,
                            target_id,
                            rng,
                        )
                    x_context = x_context[selected]
                    y_context = y_context[selected]
                    if row_text_all is not None:
                        row_text = row_text[selected]
                        row_numeric = row_numeric[selected]
                x_all[item, : len(x_context)] = x_context
                y_all[item, : len(y_context)] = y_context
                if row_text_all is not None:
                    row_text_all[item, : len(row_text)] = row_text
                    row_numeric_all[item, : len(row_numeric)] = row_numeric

            depth_norm = standardized_depth(depths_m[item], target_table.depth_mean,
                                            target_table.depth_std,
                                            getattr(target_table, "depth_normalization_clip", None))
            base = np.asarray(
                [depth_norm, np.deg2rad(latitudes[item]), np.deg2rad(longitudes[item])],
                dtype=np.float32,
            )
            q_all[item] = np.concatenate([base, target_table.task_vector])
        if return_row_metadata:
            return (
                x_all,
                y_all,
                q_all,
                row_text_all,
                query_row_text,
                row_numeric_all,
                query_row_numeric,
            )
        return x_all, y_all, q_all

    def predict_points(
        self,
        modality: str,
        latitudes,
        longitudes,
        depths_m,
        *,
        context_modalities: Sequence[str] | None = None,
        context_overrides: Mapping[str, ContextObservationOverride] | None = None,
        context_lookup_depths_m=None,
        interval: float = 0.9,
        batch_size: int = 4096,
        context_build_batch_size: int | None = None,
        prefetch_context: bool = False,
        should_cancel: Callable[[], bool] | None = None,
        use_recorded_context_metadata: bool = False,
        query_row_text_ids=None,
        query_row_numeric=None,
        statistic: str = "median",
        context_query_workers: int = 1,
    ) -> PredictionResult:
        """Predict points using plotting's median summary unless overridden.

        Query text IDs refer to the loaded embedding cache; query numeric values
        are already normalized training features with a final metadata-field
        axis. Both require recorded metadata handling. For original field values
        and validation against the training query mode, use inference.load_predictor.
        """
        if statistic not in {"mean", "median"}:
            raise ValueError("statistic must be 'mean' or 'median'")
        broadcast_inputs = [
            np.asarray(latitudes, dtype=np.float64),
            np.asarray(longitudes, dtype=np.float64),
            np.asarray(depths_m, dtype=np.float64),
        ]
        if context_lookup_depths_m is not None:
            broadcast_inputs.append(
                np.asarray(context_lookup_depths_m, dtype=np.float64)
            )
        broadcast = np.broadcast_arrays(*broadcast_inputs)
        latitudes, longitudes, depths_m = broadcast[:3]
        context_lookup_depths_m = (
            depths_m if len(broadcast) == 3 else broadcast[3]
        )
        shape = latitudes.shape
        latitudes = latitudes.ravel()
        longitudes = longitudes.ravel()
        depths_m = depths_m.ravel()
        context_lookup_depths_m = context_lookup_depths_m.ravel()
        if query_row_text_ids is not None:
            query_row_text_ids = np.broadcast_to(
                np.asarray(query_row_text_ids, dtype=np.int64), shape
            ).ravel()
        if query_row_numeric is not None:
            resources = self.dataset.row_metadata_resources
            if not use_recorded_context_metadata or resources is None:
                raise ValueError("Numeric query metadata requires use_recorded_context_metadata=True and resources")
            width = resources["numeric_field_ids"].shape[1]
            query_row_numeric = np.broadcast_to(
                np.asarray(query_row_numeric, dtype=np.float32), (*shape, width)
            ).reshape(len(latitudes), width)
        if not np.all((-90.0 <= latitudes) & (latitudes <= 90.0)):
            raise ValueError("latitudes must be in [-90, 90]")
        if not np.all((-180.0 <= longitudes) & (longitudes <= 180.0)):
            raise ValueError("longitudes must be in [-180, 180]")
        if not 0.0 < interval < 1.0:
            raise ValueError("interval must be between 0 and 1")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if context_build_batch_size is not None and context_build_batch_size < 1:
            raise ValueError("context_build_batch_size must be positive")
        if context_query_workers < 1:
            raise ValueError("context_query_workers must be positive")

        table = self._table(modality)
        context_ids = self._context_modality_ids(context_modalities)
        named_overrides = dict(context_overrides or {})
        overrides_by_id = {}
        if named_overrides:
            unknown_overrides = sorted(set(named_overrides) - set(self.modalities))
            if unknown_overrides:
                raise ValueError(
                    f"unknown context override modalities: {unknown_overrides}"
                )
            overrides_by_id = {
                self.dataset.name_to_id[name]: override
                for name, override in named_overrides.items()
                if self.dataset.name_to_id[name] in context_ids
            }
        probabilities = []
        start = 0
        active_batch_size = min(batch_size, len(latitudes)) if len(latitudes) else batch_size
        if context_build_batch_size is not None or prefetch_context:
            build_batch_size = max(
                active_batch_size,
                context_build_batch_size or active_batch_size,
            )
            executor = ThreadPoolExecutor(max_workers=1) if prefetch_context else None

            def build_context_range(begin: int, end: int) -> tuple[np.ndarray, ...]:
                return self._build_context(
                    latitudes[begin:end],
                    longitudes[begin:end],
                    depths_m[begin:end],
                    table,
                    context_ids,
                    overrides_by_id,
                    context_lookup_depths_m[begin:end],
                    return_row_metadata=use_recorded_context_metadata,
                    query_row_text_ids=(
                        None
                        if query_row_text_ids is None
                        else query_row_text_ids[begin:end]
                    ),
                    **({"query_row_numeric_values": query_row_numeric[begin:end]}
                       if query_row_numeric is not None else {}),
                    context_query_workers=context_query_workers,
                )

            def submit_context_range(
                begin: int,
            ) -> tuple[int, Future[tuple[np.ndarray, ...]] | None]:
                end = min(begin + build_batch_size, len(latitudes))
                if begin >= end or executor is None:
                    return end, None
                return end, executor.submit(build_context_range, begin, end)

            chunk_start = 0
            chunk_stop, future = submit_context_range(chunk_start)
            try:
                with torch.inference_mode():
                    while chunk_start < len(latitudes):
                        if should_cancel is not None and should_cancel():
                            raise PredictionCancelled(
                                "prediction was superseded by a newer request"
                            )
                        built = (
                            future.result()
                            if future is not None
                            else build_context_range(chunk_start, chunk_stop)
                        )
                        next_start = chunk_stop
                        next_stop, next_future = submit_context_range(next_start)

                        built_count = len(built[0])
                        built_start = 0
                        while built_start < built_count:
                            built_stop = min(
                                built_start + active_batch_size,
                                built_count,
                            )
                            built_batch = tuple(
                                None if value is None else value[built_start:built_stop]
                                for value in built
                            )
                            try:
                                probabilities.append(
                                    self._predict_pmf_built_batch(
                                        modality,
                                        table,
                                        built_batch,
                                        use_recorded_context_metadata,
                                    )
                                )
                            except torch.OutOfMemoryError as exc:
                                if self.device.type != "cuda" or active_batch_size == 1:
                                    raise
                                exc.__traceback__ = None
                                active_batch_size = max(1, active_batch_size // 2)
                                torch.cuda.empty_cache()
                                print(
                                    "[inference] CUDA OOM; retrying with batch size "
                                    f"{active_batch_size}",
                                    flush=True,
                                )
                                continue
                            built_start = built_stop

                        chunk_start, chunk_stop, future = (
                            next_start,
                            next_stop,
                            next_future,
                        )
            finally:
                if executor is not None:
                    executor.shutdown(wait=True, cancel_futures=True)

            return _prediction_result_from_pmf(
                table,
                np.concatenate(probabilities),
                interval=interval,
                shape=shape,
                statistic=statistic,
            )

        with torch.inference_mode():
            while start < len(latitudes):
                if should_cancel is not None and should_cancel():
                    raise PredictionCancelled("prediction was superseded by a newer request")
                stop = min(start + active_batch_size, len(latitudes))
                try:
                    probabilities.append(
                        self._predict_pmf_batch(
                            modality,
                            latitudes[start:stop],
                            longitudes[start:stop],
                            depths_m[start:stop],
                            table,
                            context_ids,
                            overrides_by_id,
                            context_lookup_depths_m[start:stop],
                            use_recorded_context_metadata,
                            (
                                None
                                if query_row_text_ids is None
                                else query_row_text_ids[start:stop]
                            ),
                            **({"query_row_numeric": query_row_numeric[start:stop]}
                               if query_row_numeric is not None else {}),
                        )
                    )
                except torch.OutOfMemoryError as exc:
                    if self.device.type != "cuda" or active_batch_size == 1:
                        raise
                    # Drop the traceback's reference to the failed helper frame and
                    # its tensors before asking the CUDA allocator to release cache.
                    exc.__traceback__ = None
                    active_batch_size = max(1, active_batch_size // 2)
                    torch.cuda.empty_cache()
                    print(
                        f"[inference] CUDA OOM; retrying with batch size {active_batch_size}",
                        flush=True,
                    )
                    continue
                start = stop

        return _prediction_result_from_pmf(
            table,
            np.concatenate(probabilities),
            interval=interval,
            shape=shape,
            statistic=statistic,
        )

    def _predict_pmf_batch(
        self,
        modality: str,
        latitudes: np.ndarray,
        longitudes: np.ndarray,
        depths_m: np.ndarray,
        table,
        context_ids: list[int],
        context_overrides: Mapping[int, ContextObservationOverride] | None = None,
        context_lookup_depths_m: np.ndarray | None = None,
        use_recorded_context_metadata: bool = False,
        query_row_text_ids: np.ndarray | None = None,
        query_row_numeric: np.ndarray | None = None,
    ) -> np.ndarray:
        built = self._build_context(
            latitudes,
            longitudes,
            depths_m,
            table,
            context_ids,
            context_overrides,
            context_lookup_depths_m,
            return_row_metadata=use_recorded_context_metadata,
            query_row_text_ids=query_row_text_ids,
            **({"query_row_numeric_values": query_row_numeric} if query_row_numeric is not None else {}),
        )
        return self._predict_pmf_built_batch(
            modality,
            table,
            built,
            use_recorded_context_metadata,
        )

    def _predict_pmf_built_batch(
        self,
        modality: str,
        table,
        built: tuple[np.ndarray, ...],
        use_recorded_context_metadata: bool,
    ) -> np.ndarray:
        x_context, y_context, x_query = built[:3]
        if use_recorded_context_metadata:
            (
                context_row_text_ids,
                query_row_text_ids,
                context_row_numeric,
                query_row_numeric,
            ) = built[3:]
        else:
            context_row_text_ids = query_row_text_ids = None
            context_row_numeric = query_row_numeric = None
        return predict_pmf(
            self.model, self.device, modality, x_context, y_context, x_query,
            context_row_text_ids=context_row_text_ids,
            query_row_text_ids=query_row_text_ids,
            context_row_numeric=context_row_numeric,
            query_row_numeric=query_row_numeric,
        )

    def predict_grid(
        self,
        modality: str,
        lon_grid: np.ndarray,
        lat_grid: np.ndarray,
        depth_m: float,
        **kwargs,
    ) -> PredictionResult:
        # Plotting grids are allowed to be continuous across the date line
        # (for example 170..190).  The model itself uses [-180, 180].
        query_longitudes = np.mod(np.asarray(lon_grid) + 180.0, 360.0) - 180.0
        return self.predict_points(
            modality,
            lat_grid,
            query_longitudes,
            np.full(lat_grid.shape, depth_m),
            **kwargs,
        )

    def predict_profile(
        self,
        modality: str,
        location: Location,
        depths_m: np.ndarray,
        *,
        context_modalities: Sequence[str] | None = None,
        interval: float = 0.9,
        batch_size: int = 4096,
    ) -> ProfileResult:
        depths_m = np.asarray(depths_m, dtype=np.float64)
        prediction = self.predict_points(
            modality,
            location.latitude,
            location.longitude,
            depths_m,
            context_modalities=context_modalities,
            interval=interval,
            batch_size=batch_size,
        )
        table = self._table(modality)
        center = _lat_lon_depth_to_ecef(
            np.asarray([location.latitude]),
            np.asarray([location.longitude]),
            np.asarray([location.depth_m]),
        )
        candidate_rows = np.arange(len(table.values), dtype=np.int64)
        distances = np.linalg.norm(table.ecef - center[0], axis=1)
        observed_rows = candidate_rows[distances <= location.radius_km * 1000.0]
        observed_depths = table.depth[observed_rows]
        observed_values = np.asarray(table.values[observed_rows])
        inside = np.zeros(len(observed_rows), dtype=bool)
        if observed_rows.size and isinstance(table.codec, ContinuousBinCodec):
            observed_prediction = self.predict_points(
                modality,
                table.lat[observed_rows],
                table.lon[observed_rows],
                table.depth[observed_rows],
                context_modalities=context_modalities,
                interval=interval,
                batch_size=batch_size,
            )
            inside = (observed_values >= observed_prediction.lower) & (
                observed_values <= observed_prediction.upper
            )
        return ProfileResult(
            location=location,
            depths_m=depths_m,
            mean=prediction.values,
            lower=prediction.lower,
            upper=prediction.upper,
            observed_depths_m=observed_depths,
            observed_values=observed_values,
            observed_inside_interval=inside,
        )


class EnsembleTENPredictor:
    """Uniform mixture of multiple trained TEN predictors."""

    def __init__(
        self,
        checkpoints: Sequence[str | Path],
        *,
        configs: Sequence[str | Path | None] | None = None,
        device: str | torch.device | None = None,
        context_splits: Sequence[str] | None = None,
        spatial_index_backend: str | None = None,
    ):
        if not checkpoints:
            raise ValueError("at least one checkpoint is required")
        if configs is None:
            configs = [None] * len(checkpoints)
        if len(configs) != len(checkpoints):
            raise ValueError("configs must have the same length as checkpoints")
        self.predictors = tuple(
            TENPredictor(
                checkpoint,
                config=config,
                device=device,
                context_splits=context_splits,
                spatial_index_backend=spatial_index_backend,
            )
            for checkpoint, config in zip(checkpoints, configs)
        )
        modalities = self.predictors[0].modalities
        for predictor in self.predictors[1:]:
            if predictor.modalities != modalities:
                raise ValueError(
                    "all ensemble checkpoints must expose the same modalities; "
                    f"got {modalities} and {predictor.modalities}"
                )

    @property
    def modalities(self) -> tuple[str, ...]:
        return self.predictors[0].modalities

    def _table(self, modality: str):
        table = self.predictors[0]._table(modality)
        tables = [predictor._table(modality) for predictor in self.predictors]
        for predictor in self.predictors[1:]:
            other = predictor._table(modality)
            if table.spec.target_kind != other.spec.target_kind:
                raise ValueError(
                    f"ensemble checkpoints use incompatible target kinds for {modality!r}"
                )
            if table.spec.periodic_period != other.spec.periodic_period:
                raise ValueError(
                    f"ensemble checkpoints use incompatible periodic settings for {modality!r}"
                )
        if isinstance(table.codec, ContinuousBinCodec):
            codecs = []
            for other in tables:
                if not isinstance(other.codec, ContinuousBinCodec):
                    raise ValueError(
                        f"ensemble checkpoints use incompatible codecs for {modality!r}"
                    )
                codecs.append(other.codec)
            return _TableWithCodec(table, _common_continuous_codec(modality, codecs))
        for other in tables[1:]:
            if not _codecs_are_compatible(table.codec, other.codec):
                raise ValueError(
                    f"ensemble checkpoints use incompatible codecs for {modality!r}"
                )
        return table

    def predict_points(
        self,
        modality: str,
        latitudes,
        longitudes,
        depths_m,
        *,
        context_modalities: Sequence[str] | None = None,
        interval: float = 0.9,
        batch_size: int = 4096,
    ) -> PredictionResult:
        latitudes, longitudes, depths_m = np.broadcast_arrays(
            np.asarray(latitudes, dtype=np.float64),
            np.asarray(longitudes, dtype=np.float64),
            np.asarray(depths_m, dtype=np.float64),
        )
        shape = latitudes.shape
        table = self._table(modality)
        pmfs = []
        for predictor in self.predictors:
            prediction = predictor.predict_points(
                modality,
                latitudes,
                longitudes,
                depths_m,
                context_modalities=context_modalities,
                interval=interval,
                batch_size=batch_size,
            )
            probabilities = prediction.probabilities
            predictor_table = predictor._table(modality)
            if isinstance(table.codec, ContinuousBinCodec):
                probabilities = _rebin_uniform_pmf(
                    probabilities,
                    _physical_bin_edges(predictor_table.codec),
                    table.codec.bin_edges,
                )
            pmfs.append(probabilities)
        mixture_pmf = np.mean(np.stack(pmfs, axis=0), axis=0).reshape((-1, pmfs[0].shape[-1]))
        return _prediction_result_from_pmf(
            table,
            mixture_pmf,
            interval=interval,
            shape=shape,
        )

    def predict_grid(
        self,
        modality: str,
        lon_grid: np.ndarray,
        lat_grid: np.ndarray,
        depth_m: float,
        **kwargs,
    ) -> PredictionResult:
        query_longitudes = np.mod(np.asarray(lon_grid) + 180.0, 360.0) - 180.0
        return self.predict_points(
            modality,
            lat_grid,
            query_longitudes,
            np.full(lat_grid.shape, depth_m),
            **kwargs,
        )

    def predict_profile(
        self,
        modality: str,
        location: Location,
        depths_m: np.ndarray,
        *,
        context_modalities: Sequence[str] | None = None,
        interval: float = 0.9,
        batch_size: int = 4096,
    ) -> ProfileResult:
        depths_m = np.asarray(depths_m, dtype=np.float64)
        prediction = self.predict_points(
            modality,
            location.latitude,
            location.longitude,
            depths_m,
            context_modalities=context_modalities,
            interval=interval,
            batch_size=batch_size,
        )
        table = self._table(modality)
        center = _lat_lon_depth_to_ecef(
            np.asarray([location.latitude]),
            np.asarray([location.longitude]),
            np.asarray([location.depth_m]),
        )
        candidate_rows = np.arange(len(table.values), dtype=np.int64)
        distances = np.linalg.norm(table.ecef - center[0], axis=1)
        observed_rows = candidate_rows[distances <= location.radius_km * 1000.0]
        observed_depths = table.depth[observed_rows]
        observed_values = np.asarray(table.values[observed_rows])
        inside = np.zeros(len(observed_rows), dtype=bool)
        if observed_rows.size and isinstance(table.codec, ContinuousBinCodec):
            observed_prediction = self.predict_points(
                modality,
                table.lat[observed_rows],
                table.lon[observed_rows],
                table.depth[observed_rows],
                context_modalities=context_modalities,
                interval=interval,
                batch_size=batch_size,
            )
            inside = (observed_values >= observed_prediction.lower) & (
                observed_values <= observed_prediction.upper
            )
        return ProfileResult(
            location=location,
            depths_m=depths_m,
            mean=prediction.values,
            lower=prediction.lower,
            upper=prediction.upper,
            observed_depths_m=observed_depths,
            observed_values=observed_values,
            observed_inside_interval=inside,
        )
