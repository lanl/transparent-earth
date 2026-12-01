"""Evaluate a BigBase2 checkpoint on the external comparison benchmarks.

The default ``complete`` profile starts from every usable row in each available
benchmark test file.  A deterministic one-million-row safety cap is applied per
benchmark; pass ``--all-query-rows`` for a truly uncapped run.  The legacy
``figure`` profile uses the smaller figure subsets recorded in
``configs/bigbase2/benchmark_protocol.yaml``.  Both evaluate two context modes:

* ``pretrain_no_target`` excludes the queried target modality from context.
* ``pretrain_with_target`` allows target observations from train/validation.

Those strict metrics remain the canonical ``benchmarks`` results except for
GeoLink, which uses every query row and source-defined context from Sandro's
training and predictor files.  The Colombia
geothermal-gradient benchmark additionally records a Colombia-specific variant
with truthful Colombia-specific query metadata, no Colombia BHT context, and
the configured number of neighboring Colombia gradient observations in the
with-target mode.  The exact
gradient query is excluded from those target-modality context observations.
Results are cached by checkpoint/config/protocol fingerprint and written
atomically so a concurrently running training job is never modified.
Continuous point predictions use the original V01 rule: take the PMF
expectation in configured target space, then apply any inverse target transform.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import os
import resource
import subprocess
import sys
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.model_selection import train_test_split

from data import max_point_count
from modality_catalog import (
    canonical_json,
    description_sha256,
    load_configured_row_metadata,
)
from plotting.inference import ContextObservationOverride, TENPredictor
from table_cache import configured_table_cache_path, load_table_cache, table_cache_array_summary
from train import load_config
from value_codecs import CategoricalCodec, ContinuousBinCodec


DEFAULT_RUN = Path("runs/bigbase2/v01_sandro_benchmarks")
DEFAULT_CHECKPOINT = DEFAULT_RUN / "best.pt"
DEFAULT_CONFIG = DEFAULT_RUN / "config.yaml"
DEFAULT_PROTOCOL = Path("configs/bigbase2/benchmark_protocol.yaml")
SCHEMA_VERSION = 17
DEFAULT_PROFILE = "complete"
DEFAULT_MAX_QUERY_ROWS = 1_000_000
CONTEXT_SPLITS = ("train", "val")
CONTEXT_MODES = ("pretrain_no_target", "pretrain_with_target")
COLOMBIA_CONTEXT_VARIANT = "colombia_gradient_context"
COLOMBIA_PAPER_VARIANT = "paper_range_seed42_80_20_context"
GEOLINK_CONTEXT_VARIANT = "source_defined_train_context"
GEOLINK_PAPER_VARIANT = "paper_complete_sequence50_interval50"
GEOLINK_PAPER_PREDICTORS_VARIANT = (
    "paper_complete_sequence50_interval50_predictors_only"
)
STRICT_CONTEXT_VARIANT = "strict_trainval_context"


@dataclass(frozen=True)
class BenchmarkSpec:
    key: str
    modality: str
    latitude: str
    longitude: str
    depth: str
    target: str
    kind: str
    figure_metric: str
    inverse_model_target: Callable[[np.ndarray], np.ndarray]
    accuracy_scale: float = 1.0


def _identity(values: np.ndarray) -> np.ndarray:
    return values


def _power_ten(values: np.ndarray) -> np.ndarray:
    return np.power(10.0, values)


BENCHMARK_SPECS = (
    BenchmarkSpec(
        "bottom_hole_temperature",
        "bht_temperature",
        "lat",
        "lon",
        "depth",
        "bottom_hole_temperature",
        "continuous",
        "mae",
        _identity,
    ),
    BenchmarkSpec(
        "geothermal_gradient_colombia",
        "geothermal_gradient",
        "lat",
        "lon",
        "depth",
        "geothermal_gradient",
        "continuous",
        "mae",
        _power_ten,
    ),
    BenchmarkSpec(
        "vertical_heat_flux",
        "heat_flow",
        "lat",
        "lon",
        "depth",
        "vertical_heat_flux",
        "continuous",
        "rmse",
        _power_ten,
    ),
    BenchmarkSpec(
        "global_bathymetry",
        "bathymetry",
        "lat",
        "lon",
        "depth",
        # Sandro's source files use this historical spelling.
        "bathimetry_anomaly",
        "continuous",
        "rmse",
        _identity,
    ),
    BenchmarkSpec(
        "swot_bathymetry",
        "sandro_raw_bathymetry",
        "lat",
        "lon",
        "depth_m",
        "raw_bathymetry_m",
        "continuous",
        "mae",
        _identity,
    ),
    BenchmarkSpec(
        "force_lithology",
        "force_lithology",
        "lat",
        "lon",
        "depth",
        "lithology",
        "categorical",
        "accuracy",
        _identity,
        accuracy_scale=100.0,
    ),
    BenchmarkSpec(
        "geolink_lithology",
        "geolink_lithology",
        "lat",
        "lon",
        "depth",
        "lithology",
        "categorical",
        "accuracy",
        _identity,
    ),
)

# Preserve the historical six-benchmark default. BigBase3's reproducible
# launcher opts into the seventh benchmark explicitly because older models do
# not contain the new target head.
DEFAULT_BENCHMARK_KEYS = tuple(spec.key for spec in BENCHMARK_SPECS[:4]) + tuple(
    spec.key for spec in BENCHMARK_SPECS[5:]
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--device",
        default="cpu",
        help="Inference device. CPU avoids contention with a live training run.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Inference batch size per GPU (default: 256).",
    )
    parser.add_argument(
        "--context-build-batch-size",
        type=int,
        default=1024,
        help="CPU context-construction chunk size (default: 1024).",
    )
    parser.add_argument(
        "--context-query-workers",
        type=int,
        default=1,
        help="CPU workers used by each nearest-neighbor context query (default: 1).",
    )
    parser.add_argument(
        "--no-context-prefetch",
        action="store_true",
        help="Disable asynchronous construction of the next context chunk.",
    )
    parser.add_argument(
        "--devices",
        default="0,1,2,3,4,5,6,7",
        help=(
            "Comma-separated CUDA device IDs. Each list entry launches one query "
            "shard; repeat an ID to run multiple CPU context builders against the "
            "same GPU. Results are aggregated exactly (default: all eight GPUs). "
            "Pass an empty string to disable."
        ),
    )
    parser.add_argument("--shard-index", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--shard-count", type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument(
        "--profile",
        choices=("figure", "complete", "quick"),
        default=DEFAULT_PROFILE,
        help=(
            "Complete (default) uses every usable test row up to the query "
            "cap; figure uses legacy comparison subsets; quick is an early "
            "preview of the figure subsets."
        ),
    )
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        choices=tuple(spec.key for spec in BENCHMARK_SPECS),
        default=None,
        help=(
            "Evaluate only the named benchmarks. By default all configured "
            "benchmarks are evaluated."
        ),
    )
    parser.add_argument(
        "--exclude-context-modality",
        action="append",
        default=[],
        help=(
            "Exclude one modality from every context mode and benchmark; "
            "repeat for controlled context-modality ablations."
        ),
    )
    parser.add_argument(
        "--geolink-paper-no-target-only",
        action="store_true",
        help=(
            "Evaluate only GeoLink's published sequence subset with target "
            "context excluded. Requires GeoLink to be the sole benchmark."
        ),
    )
    parser.add_argument(
        "--comparison-plot-only",
        action="store_true",
        help=(
            "Evaluate only the benchmark/context variants consumed by the "
            "comparison plot. This skips unplotted diagnostics."
        ),
    )
    parser.add_argument(
        "--quick-rows",
        type=int,
        default=128,
        help="Maximum queries per benchmark in quick mode.",
    )
    query_cap = parser.add_mutually_exclusive_group()
    query_cap.add_argument(
        "--max-query-rows",
        type=int,
        default=DEFAULT_MAX_QUERY_ROWS,
        help=(
            "Deterministic maximum query rows per benchmark "
            f"(default: {DEFAULT_MAX_QUERY_ROWS})."
        ),
    )
    query_cap.add_argument(
        "--all-query-rows",
        action="store_true",
        help="Disable the query-row cap and evaluate every usable test row.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute even when the cached result matches all fingerprints.",
    )
    parser.add_argument(
        "--if-needed",
        action="store_true",
        help="Exit immediately when a current cached result already exists.",
    )
    return parser.parse_args()


def default_output(
    profile: str,
    max_query_rows: int | None,
    benchmarks: Sequence[str] | None = None,
) -> Path:
    suffix = f"{profile}-all" if max_query_rows is None else profile
    if benchmarks is not None and set(benchmarks) != set(DEFAULT_BENCHMARK_KEYS):
        suffix += "." + "-".join(benchmarks)
    return DEFAULT_RUN / f"benchmark_metrics.{suffix}.yaml"


def file_fingerprint(path: Path) -> dict[str, Any]:
    resolved = path.expanduser().resolve()
    stat = resolved.stat()
    digest = hashlib.sha256()
    with resolved.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return {
        "path": str(resolved),
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
        "sha256": digest.hexdigest(),
    }


def expected_identity(
    checkpoint: Path,
    config: Path,
    protocol: Path,
    *,
    profile: str,
    quick_rows: int,
    max_query_rows: int | None,
    benchmarks: Sequence[str] | None = None,
    excluded_context_modalities: Sequence[str] = (),
    geolink_paper_no_target_only: bool = False,
    comparison_plot_only: bool = False,
) -> dict[str, Any]:
    from other_models.heat_flow.cohort import fingerprint
    protocol_document = load_config(protocol.expanduser().resolve())
    config_document = load_config(config.expanduser().resolve())
    text_cache = _resolve_source(
        protocol_document["benchmarks"]["geothermal_gradient_colombia"][
            "colombia_gradient_text"
        ]["cache"],
        protocol,
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "heat_flow_cohort": fingerprint() if "vertical_heat_flux" in (benchmarks or DEFAULT_BENCHMARK_KEYS) else None,
        "checkpoint": file_fingerprint(checkpoint),
        "config": file_fingerprint(config),
        "protocol": file_fingerprint(protocol),
        "resolved_protocol_sha256": description_sha256(
            canonical_json(protocol_document)
        ),
        "benchmark_text_cache": file_fingerprint(text_cache),
        "profile": profile,
        "quick_rows": quick_rows if profile == "quick" else None,
        "max_query_rows": max_query_rows,
        "benchmarks": list(
            benchmarks
            if benchmarks is not None
            else DEFAULT_BENCHMARK_KEYS
        ),
        "context_splits": list(CONTEXT_SPLITS),
        "context_modes": (
            ["pretrain_no_target"]
            if geolink_paper_no_target_only
            else list(CONTEXT_MODES)
        ),
        "excluded_context_modalities": list(excluded_context_modalities),
        "benchmark_excluded_context_modalities": (
            configured_benchmark_context_exclusions(protocol_document)
        ),
        "target_excluded_context_modalities": (
            configured_target_context_exclusions(config_document)
        ),
        "benchmark_context_variants": {
            "geothermal_gradient_colombia": [
                COLOMBIA_PAPER_VARIANT,
            ] if comparison_plot_only else [
                STRICT_CONTEXT_VARIANT,
                COLOMBIA_CONTEXT_VARIANT,
                COLOMBIA_PAPER_VARIANT,
            ],
            "geolink_lithology": (
                [GEOLINK_PAPER_VARIANT]
                if geolink_paper_no_target_only or comparison_plot_only
                else [
                    GEOLINK_CONTEXT_VARIANT,
                    GEOLINK_PAPER_VARIANT,
                    GEOLINK_PAPER_PREDICTORS_VARIANT,
                ]
            ),
        },
        "geolink_paper_no_target_only": geolink_paper_no_target_only,
        "comparison_plot_only": comparison_plot_only,
        "point_estimate": "pmf_expected_bin_center_then_inverse_target_transform",
        "row_metadata": (
            "recorded_for_trainval_context_explicit_truthful_colombia_gradient"
        ),
    }


def cached_result_is_current(path: Path, identity: dict[str, Any]) -> bool:
    if not path.is_file():
        return False
    try:
        with path.open("r", encoding="utf-8") as stream:
            document = yaml.safe_load(stream)
    except (OSError, yaml.YAMLError):
        return False
    if not isinstance(document, dict) or document.get("evaluation") != identity:
        return False
    benchmarks = document.get("benchmarks")
    if not isinstance(benchmarks, dict):
        return False
    selected = set(identity.get("benchmarks", ()))
    context_modes = tuple(identity.get("context_modes", ()))
    if not selected:
        return False
    specs = [spec for spec in BENCHMARK_SPECS if spec.key in selected]
    if len(specs) != len(selected) or not all(
        isinstance(benchmarks.get(spec.key), dict)
        and all(
            isinstance(benchmarks[spec.key].get(mode), (int, float))
            for mode in context_modes
        )
        for spec in specs
    ):
        return False
    variants = document.get("benchmark_variants")
    if not isinstance(variants, dict):
        return False
    expected_variants = identity.get("benchmark_context_variants", {})
    for benchmark in (
        "geothermal_gradient_colombia",
        "geolink_lithology",
    ):
        if benchmark not in selected:
            continue
        benchmark_variants = variants.get(benchmark)
        if not isinstance(benchmark_variants, dict) or not all(
            isinstance(benchmark_variants.get(variant), dict)
            and all(
                isinstance(benchmark_variants[variant].get(mode), (int, float))
                for mode in context_modes
            )
            for variant in expected_variants[benchmark]
        ):
            return False
    return True


def _resolve_source(path: str | Path, protocol_path: Path) -> Path:
    source = Path(path).expanduser()
    if source.is_absolute():
        return source
    project_root = Path(__file__).resolve().parents[1]
    candidates = (
        Path.cwd() / source,
        project_root / source,
        protocol_path.resolve().parent / source,
    )
    return next((candidate.resolve() for candidate in candidates if candidate.exists()), candidates[0].resolve())


def configured_benchmark_context_exclusions(
    protocol: dict[str, Any],
) -> dict[str, list[str]]:
    """Return explicit per-benchmark context exclusions from the protocol."""
    configured: dict[str, list[str]] = {}
    for benchmark, raw in protocol["benchmarks"].items():
        values = raw.get("excluded_context_modalities", [])
        if not isinstance(values, list) or not all(
            isinstance(value, str) and value for value in values
        ):
            raise ValueError(
                f"{benchmark}: excluded_context_modalities must be a list "
                "of non-empty modality names"
            )
        unique = list(dict.fromkeys(values))
        if unique:
            configured[str(benchmark)] = unique
    return configured


def configured_target_context_exclusions(
    config: dict[str, Any],
) -> dict[str, list[str]]:
    """Return directional target exclusions from resolved modality specs."""
    configured: dict[str, list[str]] = {}
    modalities = config.get("data", {}).get("modalities")
    if not isinstance(modalities, list):
        raise ValueError("config must contain data.modalities")
    names = {
        str(item.get("name"))
        for item in modalities
        if isinstance(item, dict) and isinstance(item.get("name"), str)
    }
    for raw in modalities:
        if not isinstance(raw, dict) or not isinstance(raw.get("name"), str):
            raise ValueError("every configured modality must have a string name")
        name = raw["name"]
        values = raw.get("exclude_context_modalities", [])
        if not isinstance(values, list) or not all(
            isinstance(value, str) and value for value in values
        ):
            raise ValueError(
                f"{name}: exclude_context_modalities must be a list of "
                "non-empty modality names"
            )
        unique = list(dict.fromkeys(values))
        unknown = sorted(set(unique) - names)
        if unknown:
            raise ValueError(
                f"{name}: exclude_context_modalities contains unknown "
                f"modalities: {unknown}"
            )
        if unique:
            configured[name] = unique
    return configured


def _sample_csv_rows_exact(
    path: Path,
    *,
    rows: int,
    random_state: int,
    usecols: list[str],
) -> pd.DataFrame:
    """Match ``DataFrame.sample`` row selection without loading a huge CSV."""
    with path.open("rb") as stream:
        row_count = max(0, sum(1 for _ in stream) - 1)
    if rows > row_count:
        raise ValueError(f"cannot sample {rows} rows from {path} with {row_count} rows")
    selected = np.random.RandomState(random_state).choice(
        row_count, size=rows, replace=False
    )
    output_positions = {int(row): position for position, row in enumerate(selected)}
    records: list[dict[str, str] | None] = [None] * rows
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = sorted(set(usecols) - set(reader.fieldnames or ()))
        if missing:
            raise ValueError(f"{path}: missing columns {missing}")
        for row_index, record in enumerate(reader):
            position = output_positions.get(row_index)
            if position is not None:
                records[position] = {column: record[column] for column in usecols}
    if any(record is None for record in records):
        raise RuntimeError(f"failed to read every sampled row from {path}")
    return pd.DataFrame(records)


def load_benchmark_frame(
    spec: BenchmarkSpec,
    protocol: dict[str, Any],
    protocol_path: Path,
    *,
    profile: str,
    quick_rows: int,
    max_query_rows: int | None,
) -> pd.DataFrame:
    raw = protocol["benchmarks"][spec.key]
    source = _resolve_source(raw["test_source"], protocol_path)
    usecols = [spec.latitude, spec.longitude, spec.depth, spec.target]
    subset = raw.get("figure_subset")
    source_format = str(raw.get("source_format", "csv")).lower()
    source_filter = raw.get("source_filter")
    if source_format == "parquet":
        filters = None
        if source_filter is not None:
            if (
                not isinstance(source_filter, dict)
                or set(source_filter) != {"column", "value"}
                or not isinstance(source_filter["column"], str)
            ):
                raise ValueError(
                    f"{spec.key}: source_filter must contain column and value"
                )
            filters = [
                (
                    source_filter["column"],
                    "==",
                    source_filter["value"],
                )
            ]
        frame = pd.read_parquet(source, columns=usecols, filters=filters)
    elif source_format != "csv":
        raise ValueError(f"{spec.key}: unsupported source_format {source_format!r}")
    elif (
        profile == "complete"
        or subset is None
        or raw.get("query_subset") == "all"
    ):
        frame = pd.read_csv(source, usecols=usecols)
    elif subset.get("method") == "first_rows":
        frame = pd.read_csv(source, usecols=usecols, nrows=int(subset["rows"]))
    elif subset.get("method") == "pandas_sample":
        frame = _sample_csv_rows_exact(
            source,
            rows=int(subset["rows"]),
            random_state=int(subset["random_state"]),
            usecols=usecols,
        )
    else:
        raise ValueError(f"{spec.key}: unsupported figure subset {subset!r}")

    if spec.key == "vertical_heat_flux" and source.name == "vertical_heat_flux_NGHF_africa_AB_paper_test.dat":
        from other_models.heat_flow.cohort import select
        frame = select(frame)

    for column in (spec.latitude, spec.longitude, spec.depth):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if spec.kind == "continuous":
        frame[spec.target] = pd.to_numeric(frame[spec.target], errors="coerce")
    else:
        frame[spec.target] = frame[spec.target].astype(str)
    required = [spec.latitude, spec.longitude, spec.depth, spec.target]
    frame = frame.dropna(subset=required).reset_index(drop=True)
    if max_query_rows is not None and len(frame) > max_query_rows:
        seed = int.from_bytes(
            hashlib.sha256(f"query-cap:{spec.key}".encode()).digest()[:4],
            "little",
        )
        frame = frame.sample(n=max_query_rows, random_state=seed).reset_index(
            drop=True
        )
    if profile == "quick" and len(frame) > quick_rows:
        # This second-stage sample is deliberately distinct from the figure
        # subset and is recorded as a quick preview in the output metadata.
        seed = int.from_bytes(hashlib.sha256(spec.key.encode()).digest()[:4], "little")
        frame = frame.sample(n=quick_rows, random_state=seed).reset_index(drop=True)
    if frame.empty:
        raise ValueError(f"{spec.key}: benchmark query set is empty")
    return frame


def load_gradient_colombia_context(
    protocol: dict[str, Any],
    protocol_path: Path,
    *,
    target_context_points: int,
) -> tuple[
    dict[str, dict[str, ContextObservationOverride]],
    dict[str, Any],
]:
    """Build Colombia gradient context without supplying Colombia BHT."""
    benchmark = protocol["benchmarks"]["geothermal_gradient_colombia"]
    model_query_depth_m = float(benchmark["model_query_depth_m"])
    if not np.isfinite(model_query_depth_m):
        raise ValueError("geothermal model_query_depth_m must be finite")
    if benchmark.get("context_lookup_depth") != "test_source_depth":
        raise ValueError(
            "geothermal context_lookup_depth must be test_source_depth"
        )
    context_cfg = benchmark.get("colombia_context")
    if not isinstance(context_cfg, dict):
        raise ValueError(
            "geothermal_gradient_colombia.colombia_context must be configured"
        )
    if context_cfg.get("distance_mode") != "ecef_latlon_depth":
        raise ValueError("reference geothermal context must use ecef_latlon_depth")
    if context_cfg.get("gradient_exact_query_row") != "excluded":
        raise ValueError("reference gradient context must exclude the exact query row")
    if context_cfg.get("other_test_rows") != "allowed":
        raise ValueError("reference geothermal context must allow other test rows")
    if context_cfg.get("count_policy") != "gradient_only_no_colombia_bht":
        raise ValueError(
            "Colombia context count_policy must be gradient_only_no_colombia_bht"
        )
    expected_modes = {
        "no_target_modalities": [],
        "with_target_modalities": ["geothermal_gradient"],
    }
    for key, expected in expected_modes.items():
        if context_cfg.get(key) != expected:
            raise ValueError(f"reference geothermal context {key} must be {expected}")
    expected_model_depths = {"geothermal_gradient": model_query_depth_m}
    if context_cfg.get("model_depths") != expected_model_depths:
        raise ValueError(
            "reference geothermal context model_depths must use "
            "model_query_depth_m for geothermal gradient"
        )

    source = _resolve_source(context_cfg["source"], protocol_path)
    columns = [
        "lat",
        "lon",
        "depth",
        "geothermal_gradient",
    ]
    frame = pd.read_csv(source, usecols=columns)
    for column in columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=columns).reset_index(drop=True)
    frame = frame.loc[frame["geothermal_gradient"] > 0.0].reset_index(drop=True)
    if frame.empty:
        raise ValueError("reference geothermal context source has no valid rows")

    gradient_neighbors = int(target_context_points)
    if gradient_neighbors < 0:
        raise ValueError("Colombia gradient context neighbor count must be nonnegative")
    common = {
        "latitudes": frame["lat"].to_numpy(np.float64),
        "longitudes": frame["lon"].to_numpy(np.float64),
        "depths_m": frame["depth"].to_numpy(np.float64),
        "exclude_exact_query": True,
    }
    gradient = ContextObservationOverride(
        **common,
        values=np.log10(frame["geothermal_gradient"].to_numpy(np.float64)),
        k=gradient_neighbors,
        model_depths_m=np.full(len(frame), model_query_depth_m, dtype=np.float64),
    )
    overrides = {
        "pretrain_no_target": {},
        "pretrain_with_target": {"geothermal_gradient": gradient},
    }
    provenance = {
        "source": str(source),
        "source_rows": int(len(frame)),
        "neighbor_counts": {
            "geothermal_gradient": gradient_neighbors,
        },
        "neighbor_count_policy": "configured_target_context_points",
        "distance_mode": context_cfg["distance_mode"],
        "gradient_exact_query_row": context_cfg["gradient_exact_query_row"],
        "other_test_rows": context_cfg["other_test_rows"],
        "mode_modalities": {
            "pretrain_no_target": [],
            "pretrain_with_target": ["geothermal_gradient"],
        },
        "value_transforms": {
            "geothermal_gradient": "log10",
        },
        "model_query_depth_m": model_query_depth_m,
        "context_lookup_depth": "source_depth",
        "geothermal_gradient_context_model_depth_m": model_query_depth_m,
    }
    return overrides, provenance


def load_gradient_colombia_paper_comparison(
    protocol: dict[str, Any],
    protocol_path: Path,
    *,
    row_text_id: int,
    target_context_points: int,
) -> tuple[
    pd.DataFrame,
    dict[str, dict[str, ContextObservationOverride]],
    dict[str, Any],
]:
    """Build a reproducible surrogate for the paper's random 80/20 protocol."""
    benchmark = protocol["benchmarks"]["geothermal_gradient_colombia"]
    comparison = benchmark.get("published_comparison")
    if not isinstance(comparison, dict):
        raise ValueError("geothermal published_comparison must be configured")
    source = _resolve_source(benchmark["test_source"], protocol_path)
    frame = pd.read_csv(
        source,
        usecols=["lat", "lon", "depth", "geothermal_gradient"],
    )
    for column in frame:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna().reset_index(drop=True)
    target_range = comparison.get("target_range_c_per_km")
    if (
        not isinstance(target_range, list)
        or len(target_range) != 2
        or float(target_range[0]) >= float(target_range[1])
    ):
        raise ValueError(
            "published_comparison.target_range_c_per_km must be [low, high]"
        )
    lower, upper = (float(value) for value in target_range)
    frame = frame.loc[
        frame["geothermal_gradient"].between(lower, upper)
    ].reset_index(drop=True)
    test_fraction = float(comparison.get("test_fraction", 0.2))
    random_state = int(comparison.get("random_state", 42))
    train, test = train_test_split(
        frame,
        test_size=test_fraction,
        random_state=random_state,
        shuffle=True,
    )
    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)
    neighbors = int(target_context_points)
    model_depth_m = float(benchmark["model_query_depth_m"])
    target_override = ContextObservationOverride(
        latitudes=train["lat"].to_numpy(np.float64),
        longitudes=train["lon"].to_numpy(np.float64),
        depths_m=train["depth"].to_numpy(np.float64),
        values=np.log10(train["geothermal_gradient"].to_numpy(np.float64)),
        k=neighbors,
        exclude_exact_query=True,
        model_depths_m=np.full(len(train), model_depth_m, dtype=np.float64),
        row_text_ids=row_text_id,
    )
    overrides = {
        "pretrain_no_target": {},
        "pretrain_with_target": {"geothermal_gradient": target_override},
    }
    provenance = {
        "source": str(source),
        "target_range_c_per_km": [lower, upper],
        "filtered_rows": int(len(frame)),
        "training_rows": int(len(train)),
        "test_rows": int(len(test)),
        "test_fraction": test_fraction,
        "random_state": random_state,
        "paper_split_seed_status": comparison.get("paper_split_seed_status"),
        "gradient_neighbor_count": neighbors,
        "neighbor_count_policy": "configured_target_context_points",
        "test_labels_used_as_context": 0,
    }
    return test, overrides, provenance


def load_geolink_source_context(
    protocol: dict[str, Any],
    protocol_path: Path,
) -> tuple[
    dict[str, dict[str, ContextObservationOverride]],
    dict[str, Any],
]:
    """Use all permitted Sandro GeoLink sources, independent of v40 splits."""
    benchmark = protocol["benchmarks"]["geolink_lithology"]
    context_cfg = benchmark.get("source_defined_context")
    if not isinstance(context_cfg, dict):
        raise ValueError("geolink_lithology.source_defined_context must be configured")
    if context_cfg.get("provenance_policy") != (
        "sandro_training_rows_excluding_all_benchmark_test_wells"
    ):
        raise ValueError("GeoLink context must use source-defined train/test provenance")
    if context_cfg.get("distance_mode") != "sandro_scalar_closest":
        raise ValueError("GeoLink context must reproduce Sandro's closest selector")
    if context_cfg.get("exact_query_observation") != "excluded_when_collocated":
        raise ValueError("GeoLink context must exclude a collocated closest observation")

    well_logs = context_cfg.get("well_logs")
    target_cfg = context_cfg.get("target")
    if not isinstance(well_logs, dict) or not isinstance(target_cfg, dict):
        raise ValueError("GeoLink context must configure well logs and target context")
    expected_logs = {
        "benchmark_gamma_ray",
        "benchmark_neutron_porosity",
        "benchmark_bulk_density",
        "benchmark_compressional_slowness",
    }
    if set(well_logs) != expected_logs:
        raise ValueError(f"GeoLink well-log modalities must be {sorted(expected_logs)}")
    if target_cfg.get("modality") != "geolink_lithology":
        raise ValueError("GeoLink target context modality must be geolink_lithology")
    expected_modes = {
        "no_target_modalities": list(well_logs),
        "with_target_modalities": [*well_logs, "geolink_lithology"],
    }
    for key, expected in expected_modes.items():
        if context_cfg.get(key) != expected:
            raise ValueError(f"GeoLink {key} must be {expected}")

    benchmark_test_source = _resolve_source(benchmark["test_source"], protocol_path)
    benchmark_test_wells = pd.read_csv(
        benchmark_test_source, usecols=["lat", "lon"]
    ).drop_duplicates()
    benchmark_test_well_index = pd.MultiIndex.from_frame(benchmark_test_wells)

    def load_override(
        raw: dict[str, Any],
        *,
        categorical: bool,
        exclude_benchmark_test_wells: bool = False,
    ) -> tuple[
        ContextObservationOverride, dict[str, Any]
    ]:
        source = _resolve_source(raw["source"], protocol_path)
        value_column = str(raw["value_column"])
        columns = ["lat", "lon", "depth", value_column]
        frame = pd.read_csv(source, usecols=columns)
        for column in ("lat", "lon", "depth"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        if categorical:
            frame[value_column] = frame[value_column].astype("string")
        else:
            frame[value_column] = pd.to_numeric(frame[value_column], errors="coerce")
        frame = frame.dropna(subset=columns).reset_index(drop=True)
        source_rows = len(frame)
        excluded_rows = 0
        excluded_wells = 0
        if exclude_benchmark_test_wells:
            row_wells = pd.MultiIndex.from_frame(frame[["lat", "lon"]])
            excluded_mask = row_wells.isin(benchmark_test_well_index)
            excluded_rows = int(excluded_mask.sum())
            excluded_wells = int(
                frame.loc[excluded_mask, ["lat", "lon"]]
                .drop_duplicates()
                .shape[0]
            )
            frame = frame.loc[~excluded_mask].reset_index(drop=True)
        if frame.empty:
            raise ValueError(f"GeoLink context source has no valid rows: {source}")
        values = (
            frame[value_column].astype(str).to_numpy()
            if categorical
            else frame[value_column].to_numpy(np.float64)
        )
        neighbors = int(raw["neighbors"])
        override = ContextObservationOverride(
            latitudes=frame["lat"].to_numpy(np.float64),
            longitudes=frame["lon"].to_numpy(np.float64),
            depths_m=frame["depth"].to_numpy(np.float64),
            values=values,
            k=neighbors,
            exclude_exact_query=True,
            selection_mode="sandro_scalar_closest",
        )
        return override, {
            "source": str(source),
            "source_rows": int(source_rows),
            "usable_rows": int(len(frame)),
            "value_column": value_column,
            "neighbors": neighbors,
            "benchmark_test_well_rows_removed": excluded_rows,
            "benchmark_test_wells_removed": excluded_wells,
        }

    source_overrides: dict[str, ContextObservationOverride] = {}
    source_details: dict[str, Any] = {}
    for modality, raw in well_logs.items():
        if not isinstance(raw, dict):
            raise TypeError(f"GeoLink context for {modality} must be a mapping")
        source_overrides[modality], source_details[modality] = load_override(
            raw, categorical=False
        )
    target_override, target_details = load_override(
        target_cfg,
        categorical=True,
        exclude_benchmark_test_wells=True,
    )
    overrides = {
        "pretrain_no_target": dict(source_overrides),
        "pretrain_with_target": {
            **source_overrides,
            "geolink_lithology": target_override,
        },
    }
    return overrides, {
        "provenance_policy": context_cfg["provenance_policy"],
        "distance_mode": context_cfg["distance_mode"],
        "exact_query_observation": context_cfg["exact_query_observation"],
        "benchmark_test_source": str(benchmark_test_source),
        "benchmark_test_rows_used_as_context": 0,
        "mode_modalities": {
            mode: list(mode_overrides) for mode, mode_overrides in overrides.items()
        },
        "sources": {**source_details, "geolink_lithology": target_details},
    }


def load_geolink_paper_comparison(
    protocol: dict[str, Any],
    protocol_path: Path,
    source_overrides: dict[str, dict[str, ContextObservationOverride]],
) -> tuple[
    pd.DataFrame,
    dict[str, dict[str, ContextObservationOverride]],
    dict[str, Any],
]:
    """Reconstruct the complete fixed-length sequences scored by the paper."""
    benchmark = protocol["benchmarks"]["geolink_lithology"]
    comparison = benchmark.get("published_comparison")
    if not isinstance(comparison, dict):
        raise ValueError("GeoLink published_comparison must be configured")
    sequence_size = int(comparison.get("sequence_size", 50))
    interval_size = int(comparison.get("interval_size", 100))
    if sequence_size < 1 or interval_size < 1:
        raise ValueError("GeoLink sequence and interval sizes must be positive")
    source = _resolve_source(benchmark["test_source"], protocol_path)
    columns = ["lat", "lon", "depth", "lithology"]
    frame = pd.read_csv(source, usecols=columns)
    for column in ("lat", "lon", "depth"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["lithology"] = frame["lithology"].astype(str)
    frame = frame.dropna(subset=columns).reset_index(drop=True)

    context_cfg = benchmark["source_defined_context"]
    coordinate_columns = ["lat", "lon", "depth"]
    query_coordinates = pd.MultiIndex.from_frame(frame[coordinate_columns])
    complete = np.ones(len(frame), dtype=bool)
    for raw in context_cfg["well_logs"].values():
        log_source = _resolve_source(raw["source"], protocol_path)
        available = pd.read_csv(
            log_source, usecols=coordinate_columns
        ).drop_duplicates()
        complete &= query_coordinates.isin(
            pd.MultiIndex.from_frame(available[coordinate_columns])
        )

    selected: list[int] = []
    for indices in frame.groupby(["lat", "lon"], sort=False).groups.values():
        rows = np.asarray(indices, dtype=np.int64)
        available = complete[rows]
        start = 0
        while start < len(rows) - (sequence_size - 1):
            missing = np.flatnonzero(
                ~available[start : start + sequence_size]
            )
            if len(missing) == 0:
                selected.extend(rows[start : start + sequence_size].tolist())
                start += interval_size
            else:
                start += int(missing[-1]) + 1
    queries = frame.iloc[selected].reset_index(drop=True)
    if queries.empty:
        raise ValueError("GeoLink paper comparison selected no complete sequences")

    predictor_names = tuple(context_cfg["well_logs"])
    overrides: dict[str, dict[str, ContextObservationOverride]] = {}
    for mode, configured in source_overrides.items():
        mode_overrides = dict(configured)
        for name in predictor_names:
            # The published model consumes an aligned feature row: GR, NPHI,
            # RHOB, and DTC are all observed at the depth being classified.
            # Sandro's generic context loader intentionally uses slightly
            # different scalar/vector float32 ECEF transforms, which can push
            # that collocated row below k when samples are densely spaced.
            # Use one coordinate transform for both sides of this paper-only
            # comparison so the aligned observation is retained.
            mode_overrides[name] = replace(
                mode_overrides[name],
                exclude_exact_query=False,
                selection_mode="standard",
            )
        overrides[mode] = mode_overrides
    provenance = {
        "source": str(source),
        "all_test_rows": int(len(frame)),
        "complete_rows": int(complete.sum()),
        "selected_sequence_rows": int(len(queries)),
        "sequence_size": sequence_size,
        "interval_size": interval_size,
        "predictor_exact_query_observation": "included",
        "predictor_context_selection": "aligned_coordinate_nearest",
        "target_exact_query_observation": "excluded",
        "split_comparison": comparison.get("split_comparison"),
        "published_reference_accuracy": copy.deepcopy(
            comparison.get("reference_accuracy")
        ),
    }
    return queries, overrides, provenance


def install_colombia_gradient_text(
    predictor: TENPredictor,
    protocol: dict[str, Any],
    protocol_path: Path,
    overrides: dict[str, dict[str, ContextObservationOverride]],
) -> tuple[int, dict[str, Any]]:
    """Install the frozen truthful Colombia gradient text embedding."""
    benchmark = protocol["benchmarks"]["geothermal_gradient_colombia"]
    text_cfg = benchmark.get("colombia_gradient_text")
    if not isinstance(text_cfg, dict):
        raise ValueError("colombia_gradient_text must be configured")
    for use in ("query", "context"):
        if text_cfg.get(use) != "explicit_colombia_source_and_pairing_metadata":
            raise ValueError(f"Colombia gradient {use} text must be explicit")
    cache_path = _resolve_source(text_cfg["cache"], protocol_path)
    with np.load(cache_path, allow_pickle=False) as cache:
        ids = cache["ids"].astype(str).tolist()
        embeddings = cache["embeddings"].astype(np.float32)
        descriptions = cache["descriptions"].astype(str).tolist()
        hashes = cache["description_sha256"].astype(str).tolist()
    expected_width = int(predictor.model.row_text_embeddings.shape[1])
    if ids != ["geothermal_gradient_colombia"] or embeddings.shape != (1, expected_width):
        raise ValueError("Colombia gradient text cache has unexpected contents")
    gradient_id = predictor.dataset.name_to_id["geothermal_gradient"]
    resources = predictor.dataset.row_metadata_resources
    fallback_id = int(resources["fallback_ids"][gradient_id])
    expected_description = (
        resources["descriptions"][fallback_id] + str(text_cfg["description_suffix"])
    )
    if descriptions != [expected_description] or hashes != [description_sha256(expected_description)]:
        raise ValueError("Colombia gradient text cache is stale")
    row_text_id = int(predictor.model.row_text_embeddings.shape[0])
    predictor.model.row_text_embeddings = torch.cat(
        [
            predictor.model.row_text_embeddings,
            torch.from_numpy(embeddings).to(predictor.device),
        ]
    )
    gradient_override = overrides["pretrain_with_target"]["geothermal_gradient"]
    gradient_override.row_text_ids = np.full(
        len(gradient_override.values), row_text_id, dtype=np.int64
    )
    return row_text_id, {
        "cache": str(cache_path),
        "row_text_id": row_text_id,
        "description": expected_description,
        "description_sha256": hashes[0],
    }


def _expected_continuous_values(
    probabilities: np.ndarray,
    codec: ContinuousBinCodec,
) -> np.ndarray:
    return np.asarray(probabilities, dtype=np.float64) @ codec.bin_centers.astype(
        np.float64
    )


def score_predictions(
    spec: BenchmarkSpec,
    table,
    probabilities: np.ndarray,
    targets: np.ndarray,
) -> dict[str, float | int]:
    if spec.kind == "continuous":
        if not isinstance(table.codec, ContinuousBinCodec):
            raise TypeError(f"{spec.modality}: expected a continuous codec")
        model_values = _expected_continuous_values(probabilities, table.codec)
        predictions = spec.inverse_model_target(model_values)
        truth = np.asarray(targets, dtype=np.float64)
        errors = predictions - truth
        absolute_error_sum = float(np.abs(errors).sum(dtype=np.float64))
        squared_error_sum = float(np.square(errors).sum(dtype=np.float64))
        mae = absolute_error_sum / len(truth)
        rmse = float(np.sqrt(squared_error_sum / len(truth)))
        return {
            "count": int(len(truth)),
            "absolute_error_sum": absolute_error_sum,
            "squared_error_sum": squared_error_sum,
            "mae": mae,
            "rmse": rmse,
            "figure_value": mae if spec.figure_metric == "mae" else rmse,
        }
    if not isinstance(table.codec, CategoricalCodec):
        raise TypeError(f"{spec.modality}: expected a categorical codec")
    predicted_ids = np.asarray(probabilities).argmax(axis=-1)
    predicted = np.asarray(table.codec.categories, dtype=object)[predicted_ids]
    truth = np.asarray(targets).astype(str)
    correct_count = int(np.sum(predicted.astype(str) == truth))
    accuracy_fraction = correct_count / len(truth)
    return {
        "count": int(len(truth)),
        "correct_count": correct_count,
        "accuracy_fraction": accuracy_fraction,
        "figure_value": accuracy_fraction * spec.accuracy_scale,
    }


def evaluate_benchmark(
    predictor: TENPredictor,
    spec: BenchmarkSpec,
    frame: pd.DataFrame,
    *,
    batch_size: int,
    context_build_batch_size: int | None = None,
    context_query_workers: int = 1,
    prefetch_context: bool = False,
    context_overrides_by_mode: dict[
        str, dict[str, ContextObservationOverride]
    ]
    | None = None,
    context_modalities_by_mode: dict[str, Sequence[str]] | None = None,
    context_variant: str = STRICT_CONTEXT_VARIANT,
    model_query_depth_m: float | None = None,
    query_row_text_id: int | None = None,
    excluded_context_modalities: Sequence[str] = (),
    context_modes: Sequence[str] = CONTEXT_MODES,
) -> tuple[dict[str, float], dict[str, dict[str, float | int]]]:
    all_modalities = list(predictor.modalities)
    excluded = set(excluded_context_modalities)
    values: dict[str, float] = {}
    details: dict[str, dict[str, float | int]] = {}
    context_overrides_by_mode = context_overrides_by_mode or {}
    context_modalities_by_mode = context_modalities_by_mode or {}
    context_lookup_depths_m = frame[spec.depth].to_numpy(np.float64)
    model_depths_m = context_lookup_depths_m
    if model_query_depth_m is not None:
        model_depths_m = np.full(
            len(frame), float(model_query_depth_m), dtype=np.float64
        )
    for mode in context_modes:
        configured_context_modalities = context_modalities_by_mode.get(mode)
        if configured_context_modalities is not None:
            context_modalities = list(dict.fromkeys(configured_context_modalities))
        elif mode == "pretrain_no_target":
            context_modalities = [
                name for name in all_modalities if name != spec.modality
            ]
        else:
            context_modalities = all_modalities
        context_modalities = [
            name for name in context_modalities if name not in excluded
        ]
        context_overrides = context_overrides_by_mode.get(mode)
        print(
            f"[bigbase2-eval] start benchmark={spec.key} "
            f"variant={context_variant} mode={mode} queries={len(frame)} "
            f"context_modalities={len(context_modalities)} "
            f"context_overrides={sorted((context_overrides or {}).keys())}",
            flush=True,
        )
        prediction = predictor.predict_points(
            spec.modality,
            frame[spec.latitude].to_numpy(np.float64),
            frame[spec.longitude].to_numpy(np.float64),
            model_depths_m,
            context_modalities=context_modalities,
            context_overrides=context_overrides,
            context_lookup_depths_m=context_lookup_depths_m,
            batch_size=batch_size,
            context_build_batch_size=context_build_batch_size,
            context_query_workers=context_query_workers,
            prefetch_context=prefetch_context,
            use_recorded_context_metadata=True,
            query_row_text_ids=query_row_text_id,
        )
        scored = score_predictions(
            spec,
            predictor._table(spec.modality),
            prediction.probabilities,
            frame[spec.target].to_numpy(),
        )
        values[mode] = float(scored["figure_value"])
        details[mode] = scored
        print(
            f"[bigbase2-eval] done benchmark={spec.key} "
            f"variant={context_variant} mode={mode} value={values[mode]:.6f}",
            flush=True,
        )
    return values, details


def atomic_write_yaml(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            yaml.safe_dump(document, stream, sort_keys=False)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _aggregate_mode_details(
    spec: BenchmarkSpec,
    entries: list[dict[str, Any]],
) -> dict[str, float | int]:
    count = sum(int(entry["count"]) for entry in entries)
    if count < 1:
        raise ValueError(f"{spec.key}: aggregated shard count must be positive")
    if spec.kind == "categorical":
        correct_count = sum(int(entry["correct_count"]) for entry in entries)
        accuracy = correct_count / count
        return {
            "count": count,
            "correct_count": correct_count,
            "accuracy_fraction": accuracy,
            "figure_value": accuracy * spec.accuracy_scale,
        }
    absolute_error_sum = sum(float(entry["absolute_error_sum"]) for entry in entries)
    squared_error_sum = sum(float(entry["squared_error_sum"]) for entry in entries)
    mae = absolute_error_sum / count
    rmse = float(np.sqrt(squared_error_sum / count))
    return {
        "count": count,
        "absolute_error_sum": absolute_error_sum,
        "squared_error_sum": squared_error_sum,
        "mae": mae,
        "rmse": rmse,
        "figure_value": mae if spec.figure_metric == "mae" else rmse,
    }


def aggregate_shard_documents(
    paths: list[Path],
    *,
    output: Path,
    identity: dict[str, Any],
    devices: list[str],
) -> Path:
    documents = []
    for path in paths:
        with path.open("r", encoding="utf-8") as stream:
            document = yaml.safe_load(stream)
        if not isinstance(document, dict) or document.get("evaluation") != identity:
            raise ValueError(f"invalid or stale evaluation shard: {path}")
        documents.append(document)
    shard_ids = {
        int(document["execution_shard"]["index"]) for document in documents
    }
    if shard_ids != set(range(len(documents))):
        raise ValueError(f"evaluation shards are incomplete: {sorted(shard_ids)}")

    merged = copy.deepcopy(documents[0])
    merged["generated_at"] = datetime.now(timezone.utc).isoformat()
    merged["device"] = f"cuda devices {','.join(devices)}"
    merged["execution_shard"] = {"index": 0, "count": 1}
    merged["multi_gpu_execution"] = {
        "devices": devices,
        "worker_count": len(documents),
        "query_partition": "deterministic_strided_rows",
        "metric_aggregation": "count_weighted_exact_sufficient_statistics",
    }

    merged_benchmarks: dict[str, Any] = {}
    merged_variants: dict[str, Any] = {}
    merged_details: dict[str, Any] = {}
    selected_benchmarks = set(identity["benchmarks"])
    context_modes = tuple(identity["context_modes"])
    for spec in BENCHMARK_SPECS:
        if spec.key not in selected_benchmarks:
            continue
        shard_details = [document["details"][spec.key] for document in documents]
        detail = copy.deepcopy(shard_details[0])
        detail["query_count"] = sum(int(item["query_count"]) for item in shard_details)
        detail["modes"] = {
            mode: _aggregate_mode_details(
                spec, [item["modes"][mode] for item in shard_details]
            )
            for mode in context_modes
        }
        merged_benchmarks[spec.key] = {
            mode: float(detail["modes"][mode]["figure_value"])
            for mode in context_modes
        }

        if "variants" in detail:
            variant_names = set(detail["variants"])
            if any(set(item.get("variants", {})) != variant_names for item in shard_details):
                raise ValueError(f"{spec.key}: shard variant sets differ")
            detail_variants: dict[str, Any] = {}
            value_variants: dict[str, Any] = {}
            for variant in sorted(variant_names):
                variant_detail = copy.deepcopy(detail["variants"][variant])
                variant_detail["modes"] = {
                    mode: _aggregate_mode_details(
                        spec,
                        [
                            item["variants"][variant]["modes"][mode]
                            for item in shard_details
                        ],
                    )
                    for mode in context_modes
                }
                detail_variants[variant] = variant_detail
                value_variants[variant] = {
                    mode: float(variant_detail["modes"][mode]["figure_value"])
                    for mode in context_modes
                }
            detail["variants"] = detail_variants
            merged_variants[spec.key] = value_variants
        merged_details[spec.key] = detail

    if selected_benchmarks == set(DEFAULT_BENCHMARK_KEYS):
        merged_benchmarks["swot_bathymetry"] = {
            "pretrain_no_target": None,
            "pretrain_with_target": None,
        }
    merged["benchmarks"] = merged_benchmarks
    merged["benchmark_variants"] = merged_variants
    merged["details"] = merged_details
    rss_values = [
        int(document["resource_usage"]["max_resident_set_kib"])
        for document in documents
    ]
    merged["resource_usage"] = {
        "max_resident_set_kib_per_worker": rss_values,
        "max_resident_set_kib_sum": sum(rss_values),
        "table_cache_mmap_gib_per_worker": documents[0]["resource_usage"][
            "table_cache_mmap_gib"
        ],
    }
    atomic_write_yaml(output, merged)
    print(f"[bigbase2-eval] aggregated {len(paths)} GPU shards into {output}")
    return output


def run_multi_gpu_evaluation(args: argparse.Namespace, devices: list[str]) -> Path:
    output = args.output.expanduser().resolve()
    checkpoint = args.checkpoint.expanduser().resolve()
    config = args.config.expanduser().resolve()
    protocol = args.protocol.expanduser().resolve()
    identity = expected_identity(
        checkpoint,
        config,
        protocol,
        profile=args.profile,
        quick_rows=args.quick_rows,
        max_query_rows=args.max_query_rows,
        benchmarks=args.benchmarks,
        excluded_context_modalities=args.exclude_context_modality,
        geolink_paper_no_target_only=args.geolink_paper_no_target_only,
        comparison_plot_only=args.comparison_plot_only,
    )
    if not args.force and cached_result_is_current(output, identity):
        print(f"[bigbase2-eval] current cached metrics: {output}")
        return output

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="bigbase2-eval-shards-") as temporary:
        temporary_path = Path(temporary)
        processes: list[tuple[subprocess.Popen, Any, Path, Path]] = []
        for shard_index, device in enumerate(devices):
            shard_output = temporary_path / f"shard-{shard_index}.yaml"
            shard_log = temporary_path / f"shard-{shard_index}.log"
            command = [
                sys.executable,
                "-m",
                "evaluations.evaluate_bigbase2_benchmarks",
                "--checkpoint",
                str(checkpoint),
                "--config",
                str(config),
                "--protocol",
                str(protocol),
                "--output",
                str(shard_output),
                "--device",
                "cuda",
                "--devices",
                "",
                "--batch-size",
                str(args.batch_size),
                "--context-build-batch-size",
                str(args.context_build_batch_size),
                "--context-query-workers",
                str(args.context_query_workers),
                "--profile",
                args.profile,
                "--quick-rows",
                str(args.quick_rows),
                "--shard-index",
                str(shard_index),
                "--shard-count",
                str(len(devices)),
                "--force",
            ]
            if args.no_context_prefetch:
                command.append("--no-context-prefetch")
            if args.geolink_paper_no_target_only:
                command.append("--geolink-paper-no-target-only")
            if args.comparison_plot_only:
                command.append("--comparison-plot-only")
            for modality in args.exclude_context_modality:
                command.extend(["--exclude-context-modality", modality])
            command.extend(["--benchmarks", *args.benchmarks])
            if args.max_query_rows is None:
                command.append("--all-query-rows")
            else:
                command.extend(["--max-query-rows", str(args.max_query_rows)])
            environment = os.environ.copy()
            environment["CUDA_VISIBLE_DEVICES"] = device
            log_stream = shard_log.open("w", encoding="utf-8")
            process = subprocess.Popen(
                command,
                cwd=Path(__file__).resolve().parents[1],
                env=environment,
                stdout=log_stream,
                stderr=subprocess.STDOUT,
                text=True,
            )
            processes.append((process, log_stream, shard_output, shard_log))
        print(
            f"[bigbase2-eval] launched {len(devices)} GPU shards on "
            f"devices={','.join(devices)} batch_size={args.batch_size}",
            flush=True,
        )
        failures = []
        for process, log_stream, shard_output, shard_log in processes:
            return_code = process.wait()
            log_stream.close()
            if return_code != 0:
                failures.append((return_code, shard_log))
        if failures:
            messages = []
            for return_code, shard_log in failures:
                tail = shard_log.read_text(encoding="utf-8", errors="replace")[-4000:]
                messages.append(f"{shard_log} exit={return_code}\n{tail}")
            raise RuntimeError("multi-GPU evaluation failed:\n" + "\n".join(messages))
        return aggregate_shard_documents(
            [item[2] for item in processes],
            output=output,
            identity=identity,
            devices=devices,
        )


def run_evaluation(args: argparse.Namespace) -> Path:
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    if args.context_build_batch_size < 1:
        raise ValueError("--context-build-batch-size must be positive")
    if args.context_query_workers < 1:
        raise ValueError("--context-query-workers must be positive")
    if args.quick_rows < 1:
        raise ValueError("--quick-rows must be positive")
    if args.max_query_rows is not None and args.max_query_rows < 1:
        raise ValueError("--max-query-rows must be positive")
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        raise ValueError("shard index must satisfy 0 <= index < shard count")
    if args.geolink_paper_no_target_only and args.benchmarks != [
        "geolink_lithology"
    ]:
        raise ValueError(
            "--geolink-paper-no-target-only requires "
            "--benchmarks geolink_lithology"
        )
    checkpoint = args.checkpoint.expanduser().resolve()
    config_path = args.config.expanduser().resolve()
    protocol_path = args.protocol.expanduser().resolve()
    output = (
        args.output
        or default_output(args.profile, args.max_query_rows, args.benchmarks)
    ).expanduser().resolve()
    for path in (checkpoint, config_path, protocol_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    identity = expected_identity(
        checkpoint,
        config_path,
        protocol_path,
        profile=args.profile,
        quick_rows=args.quick_rows,
        max_query_rows=args.max_query_rows,
        benchmarks=args.benchmarks,
        excluded_context_modalities=args.exclude_context_modality,
        geolink_paper_no_target_only=args.geolink_paper_no_target_only,
        comparison_plot_only=args.comparison_plot_only,
    )
    if not args.force and cached_result_is_current(output, identity):
        print(f"[bigbase2-eval] current cached metrics: {output}")
        return output

    protocol = load_config(protocol_path)
    if not isinstance(protocol, dict) or not isinstance(protocol.get("benchmarks"), dict):
        raise ValueError("benchmark protocol must contain a benchmarks mapping")
    config = load_config(config_path)
    data_cfg = config["data"]
    modality_names = {item["name"] for item in data_cfg["modalities"]}
    unknown_exclusions = sorted(
        set(args.exclude_context_modality) - modality_names
    )
    if unknown_exclusions:
        raise ValueError(
            f"unknown excluded context modalities: {unknown_exclusions}"
        )
    benchmark_context_exclusions = configured_benchmark_context_exclusions(protocol)
    target_context_exclusions = configured_target_context_exclusions(config)
    unknown_benchmark_exclusions = sorted(
        {
            modality
            for exclusions in benchmark_context_exclusions.values()
            for modality in exclusions
        }
        - modality_names
    )
    if unknown_benchmark_exclusions:
        raise ValueError(
            "unknown benchmark-specific excluded context modalities: "
            f"{unknown_benchmark_exclusions}"
        )
    row_metadata = load_configured_row_metadata(
        config["model"], data_cfg["modalities"], config_path=config_path
    )
    table_cache_path = configured_table_cache_path(config, config_path=config_path)
    if table_cache_path is None:
        raise ValueError("BigBase2 evaluation requires the configured table cache")
    tables = load_table_cache(table_cache_path, config, row_metadata)
    summary = table_cache_array_summary(tables)
    print(
        f"[bigbase2-eval] table cache={table_cache_path} "
        f"mmap_gib={summary['mmap_bytes'] / 1024**3:.3f} device={args.device}",
        flush=True,
    )
    predictor = TENPredictor(
        checkpoint,
        config=config_path,
        device=args.device,
        context_splits=CONTEXT_SPLITS,
        preloaded_tables=tables,
        row_metadata_resources=row_metadata,
        diagnostics=False,
    )
    gradient_colombia_overrides, gradient_colombia_provenance = (
        load_gradient_colombia_context(
            protocol, protocol_path,
            target_context_points=max_point_count(predictor.dataset.target_context_points),
        )
    )
    gradient_colombia_text_id, gradient_colombia_text_provenance = (
        install_colombia_gradient_text(
            predictor,
            protocol,
            protocol_path,
            gradient_colombia_overrides,
        )
    )
    (
        gradient_paper_frame,
        gradient_paper_overrides,
        gradient_paper_provenance,
    ) = load_gradient_colombia_paper_comparison(
        protocol,
        protocol_path,
        row_text_id=gradient_colombia_text_id,
        target_context_points=max_point_count(predictor.dataset.target_context_points),
    )

    benchmark_values: dict[str, dict[str, float | None]] = {}
    benchmark_variants: dict[str, Any] = {}
    details: dict[str, Any] = {}
    selected_benchmarks = set(args.benchmarks)
    for spec in BENCHMARK_SPECS:
        if spec.key not in selected_benchmarks:
            continue
        if spec.key == "geolink_lithology":
            geolink_overrides, geolink_provenance = load_geolink_source_context(
                protocol, protocol_path
            )
            (
                geolink_paper_frame,
                geolink_paper_overrides,
                geolink_paper_provenance,
            ) = load_geolink_paper_comparison(
                protocol,
                protocol_path,
                geolink_overrides,
            )
        benchmark_protocol = protocol["benchmarks"][spec.key]
        excluded_context_modalities = list(
            dict.fromkeys(
                [
                    *args.exclude_context_modality,
                    *benchmark_context_exclusions.get(spec.key, ()),
                    *target_context_exclusions.get(spec.modality, ()),
                ]
            )
        )
        model_query_depth_m = benchmark_protocol.get("model_query_depth_m")
        if model_query_depth_m is not None:
            model_query_depth_m = float(model_query_depth_m)
        frame = load_benchmark_frame(
            spec,
            protocol,
            protocol_path,
            profile=args.profile,
            quick_rows=args.quick_rows,
            max_query_rows=args.max_query_rows,
        )
        if args.shard_count > 1:
            frame = frame.iloc[args.shard_index :: args.shard_count].reset_index(
                drop=True
            )
            if frame.empty:
                raise ValueError(
                    f"{spec.key}: shard {args.shard_index}/{args.shard_count} is empty"
                )
        if args.geolink_paper_no_target_only:
            paper_queries = geolink_paper_frame
            if (
                args.max_query_rows is not None
                and len(paper_queries) > args.max_query_rows
            ):
                paper_queries = paper_queries.sample(
                    n=args.max_query_rows, random_state=42
                ).reset_index(drop=True)
            if args.profile == "quick" and len(paper_queries) > args.quick_rows:
                paper_queries = paper_queries.sample(
                    n=args.quick_rows, random_state=42
                ).reset_index(drop=True)
            if args.shard_count > 1:
                paper_queries = paper_queries.iloc[
                    args.shard_index :: args.shard_count
                ].reset_index(drop=True)
            paper_values, paper_details = evaluate_benchmark(
                predictor,
                spec,
                paper_queries,
                batch_size=args.batch_size,
                context_build_batch_size=args.context_build_batch_size,
                context_query_workers=args.context_query_workers,
                prefetch_context=not args.no_context_prefetch,
                excluded_context_modalities=excluded_context_modalities,
                context_overrides_by_mode=geolink_paper_overrides,
                context_variant=GEOLINK_PAPER_VARIANT,
                model_query_depth_m=model_query_depth_m,
                context_modes=("pretrain_no_target",),
            )
            benchmark_values[spec.key] = dict(paper_values)
            benchmark_variants[spec.key] = {
                GEOLINK_PAPER_VARIANT: dict(paper_values)
            }
            details[spec.key] = {
                "modality": spec.modality,
                "query_count": int(len(paper_queries)),
                "figure_metric": spec.figure_metric,
                "modes": copy.deepcopy(paper_details),
                "variants": {
                    GEOLINK_PAPER_VARIANT: {
                        "context_policy": (
                            "complete_sequence_rows_with_exact_predictor_observations"
                        ),
                        "provenance": geolink_paper_provenance,
                        "modes": paper_details,
                    }
                },
            }
            continue
        if args.comparison_plot_only and spec.key in {
            "geothermal_gradient_colombia",
            "geolink_lithology",
        }:
            if spec.key == "geothermal_gradient_colombia":
                variant = COLOMBIA_PAPER_VARIANT
                paper_queries = gradient_paper_frame
                paper_overrides = gradient_paper_overrides
                paper_provenance = gradient_paper_provenance
                query_row_text_id = gradient_colombia_text_id
                context_policy = "fixed_training_rows_only_no_held_out_labels"
                text_provenance = gradient_colombia_text_provenance
            else:
                variant = GEOLINK_PAPER_VARIANT
                paper_queries = geolink_paper_frame
                paper_overrides = geolink_paper_overrides
                paper_provenance = geolink_paper_provenance
                query_row_text_id = None
                context_policy = (
                    "complete_sequence_rows_with_exact_predictor_observations"
                )
                text_provenance = None
            if (
                args.max_query_rows is not None
                and len(paper_queries) > args.max_query_rows
            ):
                paper_queries = paper_queries.sample(
                    n=args.max_query_rows, random_state=42
                ).reset_index(drop=True)
            if args.profile == "quick" and len(paper_queries) > args.quick_rows:
                paper_queries = paper_queries.sample(
                    n=args.quick_rows, random_state=42
                ).reset_index(drop=True)
            if args.shard_count > 1:
                paper_queries = paper_queries.iloc[
                    args.shard_index :: args.shard_count
                ].reset_index(drop=True)
            paper_values, paper_details = evaluate_benchmark(
                predictor,
                spec,
                paper_queries,
                batch_size=args.batch_size,
                context_build_batch_size=args.context_build_batch_size,
                context_query_workers=args.context_query_workers,
                prefetch_context=not args.no_context_prefetch,
                excluded_context_modalities=excluded_context_modalities,
                context_overrides_by_mode=paper_overrides,
                context_variant=variant,
                model_query_depth_m=model_query_depth_m,
                query_row_text_id=query_row_text_id,
            )
            benchmark_values[spec.key] = dict(paper_values)
            benchmark_variants[spec.key] = {variant: dict(paper_values)}
            variant_details = {
                "context_policy": context_policy,
                "provenance": paper_provenance,
                "modes": paper_details,
            }
            if text_provenance is not None:
                variant_details["text_provenance"] = text_provenance
            details[spec.key] = {
                "modality": spec.modality,
                "query_count": int(len(paper_queries)),
                "figure_metric": spec.figure_metric,
                "modes": copy.deepcopy(paper_details),
                "excluded_context_modalities": excluded_context_modalities,
                "variants": {variant: variant_details},
            }
            continue
        if spec.key == "geolink_lithology":
            strict_values, strict_details = evaluate_benchmark(
                predictor,
                spec,
                frame,
                batch_size=args.batch_size,
                context_build_batch_size=args.context_build_batch_size,
                context_query_workers=args.context_query_workers,
                prefetch_context=not args.no_context_prefetch,
                excluded_context_modalities=excluded_context_modalities,
                context_overrides_by_mode=geolink_overrides,
                context_variant=GEOLINK_CONTEXT_VARIANT,
                model_query_depth_m=model_query_depth_m,
            )
        else:
            strict_values, strict_details = evaluate_benchmark(
                predictor,
                spec,
                frame,
                batch_size=args.batch_size,
                context_build_batch_size=args.context_build_batch_size,
                context_query_workers=args.context_query_workers,
                prefetch_context=not args.no_context_prefetch,
                excluded_context_modalities=excluded_context_modalities,
                model_query_depth_m=model_query_depth_m,
            )
        benchmark_values[spec.key] = strict_values
        detail_entry = {
            "modality": spec.modality,
            "query_count": int(len(frame)),
            "figure_metric": spec.figure_metric,
            "modes": strict_details,
            "excluded_context_modalities": excluded_context_modalities,
        }
        if model_query_depth_m is not None:
            detail_entry["query_geometry"] = {
                "model_depth_m": model_query_depth_m,
                "context_lookup_depth": "test_source_depth",
            }
        if spec.key == "geothermal_gradient_colombia":
            colombia_values, colombia_details = evaluate_benchmark(
                predictor,
                spec,
                frame,
                batch_size=args.batch_size,
                context_build_batch_size=args.context_build_batch_size,
                context_query_workers=args.context_query_workers,
                prefetch_context=not args.no_context_prefetch,
                excluded_context_modalities=excluded_context_modalities,
                context_overrides_by_mode=gradient_colombia_overrides,
                context_variant=COLOMBIA_CONTEXT_VARIANT,
                model_query_depth_m=model_query_depth_m,
                query_row_text_id=gradient_colombia_text_id,
            )
            paper_queries = gradient_paper_frame
            if (
                args.max_query_rows is not None
                and len(paper_queries) > args.max_query_rows
            ):
                paper_queries = paper_queries.sample(
                    n=args.max_query_rows, random_state=42
                ).reset_index(drop=True)
            if args.profile == "quick" and len(paper_queries) > args.quick_rows:
                paper_queries = paper_queries.sample(
                    n=args.quick_rows, random_state=42
                ).reset_index(drop=True)
            if args.shard_count > 1:
                paper_queries = paper_queries.iloc[
                    args.shard_index :: args.shard_count
                ].reset_index(drop=True)
            paper_values, paper_details = evaluate_benchmark(
                predictor,
                spec,
                paper_queries,
                batch_size=args.batch_size,
                context_build_batch_size=args.context_build_batch_size,
                context_query_workers=args.context_query_workers,
                prefetch_context=not args.no_context_prefetch,
                excluded_context_modalities=excluded_context_modalities,
                context_overrides_by_mode=gradient_paper_overrides,
                context_variant=COLOMBIA_PAPER_VARIANT,
                model_query_depth_m=model_query_depth_m,
                query_row_text_id=gradient_colombia_text_id,
            )
            benchmark_variants[spec.key] = {
                STRICT_CONTEXT_VARIANT: dict(strict_values),
                COLOMBIA_CONTEXT_VARIANT: dict(colombia_values),
                COLOMBIA_PAPER_VARIANT: dict(paper_values),
            }
            detail_entry["variants"] = {
                STRICT_CONTEXT_VARIANT: {
                    "context_policy": "train_and_validation_only",
                    "modes": copy.deepcopy(strict_details),
                },
                COLOMBIA_CONTEXT_VARIANT: {
                    "context_policy": "colombia_gradient_only_no_colombia_bht",
                    "provenance": gradient_colombia_provenance,
                    "text_provenance": gradient_colombia_text_provenance,
                    "modes": colombia_details,
                },
                COLOMBIA_PAPER_VARIANT: {
                    "context_policy": (
                        "fixed_training_rows_only_no_held_out_labels"
                    ),
                    "provenance": gradient_paper_provenance,
                    "text_provenance": gradient_colombia_text_provenance,
                    "modes": paper_details,
                },
            }
        elif spec.key == "geolink_lithology":
            paper_queries = geolink_paper_frame
            if (
                args.max_query_rows is not None
                and len(paper_queries) > args.max_query_rows
            ):
                paper_queries = paper_queries.sample(
                    n=args.max_query_rows, random_state=42
                ).reset_index(drop=True)
            if args.profile == "quick" and len(paper_queries) > args.quick_rows:
                paper_queries = paper_queries.sample(
                    n=args.quick_rows, random_state=42
                ).reset_index(drop=True)
            if args.shard_count > 1:
                paper_queries = paper_queries.iloc[
                    args.shard_index :: args.shard_count
                ].reset_index(drop=True)
            paper_values, paper_details = evaluate_benchmark(
                predictor,
                spec,
                paper_queries,
                batch_size=args.batch_size,
                context_build_batch_size=args.context_build_batch_size,
                context_query_workers=args.context_query_workers,
                prefetch_context=not args.no_context_prefetch,
                excluded_context_modalities=excluded_context_modalities,
                context_overrides_by_mode=geolink_paper_overrides,
                context_variant=GEOLINK_PAPER_VARIANT,
                model_query_depth_m=model_query_depth_m,
            )
            predictor_names = list(
                protocol["benchmarks"]["geolink_lithology"]
                ["source_defined_context"]["well_logs"]
            )
            predictor_context_modalities = {
                "pretrain_no_target": predictor_names,
                "pretrain_with_target": [*predictor_names, spec.modality],
            }
            predictor_values, predictor_details = evaluate_benchmark(
                predictor,
                spec,
                paper_queries,
                batch_size=args.batch_size,
                context_build_batch_size=args.context_build_batch_size,
                context_query_workers=args.context_query_workers,
                prefetch_context=not args.no_context_prefetch,
                excluded_context_modalities=excluded_context_modalities,
                context_overrides_by_mode=geolink_paper_overrides,
                context_modalities_by_mode=predictor_context_modalities,
                context_variant=GEOLINK_PAPER_PREDICTORS_VARIANT,
                model_query_depth_m=model_query_depth_m,
            )
            benchmark_variants[spec.key] = {
                GEOLINK_CONTEXT_VARIANT: dict(strict_values),
                GEOLINK_PAPER_VARIANT: dict(paper_values),
                GEOLINK_PAPER_PREDICTORS_VARIANT: dict(predictor_values),
            }
            detail_entry["variants"] = {
                GEOLINK_CONTEXT_VARIANT: {
                    "context_policy": (
                        "sandro_training_rows_excluding_benchmark_test_wells"
                    ),
                    "query_policy": (
                        "all_benchmark_test_rows"
                        if args.max_query_rows is None
                        else "deterministic_capped_benchmark_test_rows"
                    ),
                    "provenance": geolink_provenance,
                    "modes": copy.deepcopy(strict_details),
                },
                GEOLINK_PAPER_VARIANT: {
                    "context_policy": (
                        "complete_sequence_rows_with_exact_predictor_observations"
                    ),
                    "provenance": geolink_paper_provenance,
                    "modes": paper_details,
                },
                GEOLINK_PAPER_PREDICTORS_VARIANT: {
                    "context_policy": (
                        "published_four_predictors_only_with_aligned_observations"
                    ),
                    "provenance": geolink_paper_provenance,
                    "context_modalities_by_mode": predictor_context_modalities,
                    "modes": predictor_details,
                },
            }
        details[spec.key] = detail_entry
    if selected_benchmarks == set(DEFAULT_BENCHMARK_KEYS):
        benchmark_values["swot_bathymetry"] = {
            "pretrain_no_target": None,
            "pretrain_with_target": None,
        }

    document = {
        "schema_version": SCHEMA_VERSION,
        "evaluation": identity,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "device": str(predictor.device),
        "benchmark_profile": args.profile,
        "max_query_rows": args.max_query_rows,
        "context_pipeline": {
            "gpu_batch_size": args.batch_size,
            "build_batch_size": args.context_build_batch_size,
            "query_workers": args.context_query_workers,
            "prefetch": not args.no_context_prefetch,
            "excluded_modalities": list(args.exclude_context_modality),
            "benchmark_excluded_modalities": benchmark_context_exclusions,
            "target_excluded_modalities": target_context_exclusions,
        },
        "execution_shard": {
            "index": int(args.shard_index),
            "count": int(args.shard_count),
        },
        "benchmarks": benchmark_values,
        "benchmark_variants": benchmark_variants,
        "details": details,
        "resource_usage": {
            "max_resident_set_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
            "table_cache_mmap_gib": summary["mmap_bytes"] / 1024**3,
        },
    }
    atomic_write_yaml(output, document)
    print(f"[bigbase2-eval] wrote {output}")
    return output


def main() -> None:
    args = parse_args()
    args.benchmarks = list(
        dict.fromkeys(
            args.benchmarks
            if args.benchmarks is not None
            else DEFAULT_BENCHMARK_KEYS
        )
    )
    if args.all_query_rows:
        args.max_query_rows = None
    if args.output is None:
        args.output = default_output(
            args.profile, args.max_query_rows, args.benchmarks
        )
    devices = (
        [item.strip() for item in args.devices.split(",") if item.strip()]
        if args.devices
        else []
    )
    if len(devices) > 1:
        if args.shard_count != 1 or args.shard_index != 0:
            raise ValueError("nested multi-GPU evaluation is not supported")
        run_multi_gpu_evaluation(args, devices)
    else:
        if devices:
            os.environ["CUDA_VISIBLE_DEVICES"] = devices[0]
            args.device = "cuda"
        run_evaluation(args)


if __name__ == "__main__":
    main()
