"""Inspect context-modality attention for the eight BigBase4 figure benchmarks.

The analysis reproduces the with-target query/context protocols used by
``evaluate_bigbase4_eight_benchmark_figure`` and evaluates a deterministic
sample from each benchmark pool. Attention is captured from the model's normal
forward pass and normalized over real context tokens before aggregation.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import textwrap
from typing import Any, Mapping, Sequence

os.environ.setdefault("MPLCONFIGDIR", "/tmp/ten-matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from data import max_point_count
from evaluations.attention_analysis import (
    aggregate_context_attention,
    capture_query_attention,
)
from evaluations.evaluate_bath2_paper import (
    TARGET_MODALITY as BATHYMETRY_MODALITY,
    audit_no_test_leakage,
    benchmark_frame as bathymetry_benchmark_frame,
    context_modalities as bathymetry_context_modalities,
)
from evaluations.evaluate_bigbase2_benchmarks import (
    BENCHMARK_SPECS,
    CONTEXT_SPLITS,
    ContextObservationOverride,
    configured_benchmark_context_exclusions,
    configured_target_context_exclusions,
    install_colombia_gradient_text,
    load_benchmark_frame,
    load_geolink_paper_comparison,
    load_geolink_source_context,
    load_gradient_colombia_context,
    load_gradient_colombia_paper_comparison,
)
from modality_catalog import load_configured_row_metadata
from plotting.inference import TENPredictor
from spatial_index_service import (
    SOCKET_ENV,
    launch_configured_node_local_service,
    normalize_spatial_index_config,
)
from table_cache import configured_table_cache_path, load_table_cache
from train import load_config


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = Path("runs/bigbase4/v02_node_local_spatial_index_2node")
DEFAULT_PROTOCOL = Path("configs/bigbase3/benchmark_protocol.yaml")
SCHEMA_VERSION = 1
FOCUSED_KEYS = (
    "bottom_hole_temperature",
    "geothermal_gradient_colombia",
    "vertical_heat_flux",
    "force_lithology",
    "geolink_lithology",
)
CASE_ORDER = (
    "bottom_hole_temperature",
    "geothermal_gradient_colombia",
    "vertical_heat_flux",
    "gebco",
    "seamounts",
    "deeps",
    "force_lithology",
    "geolink_lithology",
)
CASE_TITLES = {
    "bottom_hole_temperature": "1) Bottom-hole Temperature",
    "geothermal_gradient_colombia": "2) Geothermal Gradient",
    "vertical_heat_flux": "3) Vertical Heat Flux",
    "gebco": "4) Filtered GEBCO Bathymetry",
    "seamounts": "5) Seamount Summits",
    "deeps": "6) Ocean Deeps",
    "force_lithology": "7) Lithology — FORCE",
    "geolink_lithology": "8) Lithology — GeoLink",
}


def finite_mean(values: np.ndarray, axis) -> np.ndarray:
    """Mean over finite entries without warnings for entirely absent modalities."""
    finite = np.isfinite(values)
    count = finite.sum(axis=axis)
    total = np.where(finite, values, 0.0).sum(axis=axis, dtype=np.float64)
    return np.divide(
        total,
        count,
        out=np.full(np.shape(total), np.nan, dtype=np.float64),
        where=count > 0,
    )


class BenchmarkCase:
    def __init__(
        self,
        *,
        key: str,
        modality: str,
        frame: pd.DataFrame,
        latitude: str,
        longitude: str,
        depth: str,
        context_modalities: Sequence[str],
        context_overrides: Mapping[str, ContextObservationOverride] | None = None,
        model_query_depth_m: float | None = None,
        query_row_text_id: int | None = None,
        use_recorded_context_metadata: bool,
        protocol_variant: str,
        excluded_context_modalities: Sequence[str] = (),
    ):
        self.key = key
        self.modality = modality
        self.frame = frame
        self.latitude = latitude
        self.longitude = longitude
        self.depth = depth
        self.context_modalities = tuple(context_modalities)
        self.context_overrides = dict(context_overrides or {})
        self.model_query_depth_m = model_query_depth_m
        self.query_row_text_id = query_row_text_id
        self.use_recorded_context_metadata = use_recorded_context_metadata
        self.protocol_variant = protocol_variant
        self.excluded_context_modalities = tuple(excluded_context_modalities)


def resolve(path: Path) -> Path:
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def path_identity(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def deterministic_sample(frame: pd.DataFrame, count: int, seed: int, key: str) -> pd.DataFrame:
    if len(frame) <= count:
        return frame.reset_index(drop=True)
    digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    case_seed = int.from_bytes(digest[:8], "little")
    rng = np.random.default_rng(case_seed)
    rows = np.sort(rng.choice(len(frame), size=count, replace=False))
    return frame.iloc[rows].reset_index(drop=True)


def _cap_paper_frame(frame: pd.DataFrame, maximum: int, seed: int = 42) -> pd.DataFrame:
    if len(frame) <= maximum:
        return frame.reset_index(drop=True)
    return frame.sample(n=maximum, random_state=seed).reset_index(drop=True)


def build_cases(
    predictor: TENPredictor,
    config: dict[str, Any],
    protocol: dict[str, Any],
    protocol_path: Path,
    *,
    maximum_query_rows: int,
    selected_keys: Sequence[str] = CASE_ORDER,
) -> list[BenchmarkCase]:
    selected_key_set = set(selected_keys)
    unknown = sorted(selected_key_set - set(CASE_ORDER))
    if unknown:
        raise ValueError(f"unknown benchmark attention cases: {unknown}")
    spec_by_key = {spec.key: spec for spec in BENCHMARK_SPECS}
    benchmark_exclusions = configured_benchmark_context_exclusions(protocol)
    target_exclusions = configured_target_context_exclusions(config)

    gradient_text_id = None
    gradient_frame = gradient_overrides = None
    if "geothermal_gradient_colombia" in selected_key_set:
        gradient_context, _ = load_gradient_colombia_context(
            protocol, protocol_path,
            target_context_points=max_point_count(predictor.dataset.target_context_points),
        )
        gradient_text_id, _ = install_colombia_gradient_text(
            predictor,
            protocol,
            protocol_path,
            gradient_context,
        )
        gradient_frame, gradient_overrides, _ = load_gradient_colombia_paper_comparison(
            protocol,
            protocol_path,
            row_text_id=gradient_text_id,
            target_context_points=max_point_count(predictor.dataset.target_context_points),
        )
    geolink_frame = geolink_overrides = None
    if "geolink_lithology" in selected_key_set:
        geolink_source_overrides, _ = load_geolink_source_context(protocol, protocol_path)
        geolink_frame, geolink_overrides, _ = load_geolink_paper_comparison(
            protocol,
            protocol_path,
            geolink_source_overrides,
        )

    cases: list[BenchmarkCase] = []
    all_modalities = list(predictor.modalities)
    for key in FOCUSED_KEYS:
        if key not in selected_key_set:
            continue
        spec = spec_by_key[key]
        exclusions = list(
            dict.fromkeys(
                [
                    *benchmark_exclusions.get(key, ()),
                    *target_exclusions.get(spec.modality, ()),
                ]
            )
        )
        context_names = [name for name in all_modalities if name not in exclusions]
        benchmark_cfg = protocol["benchmarks"][key]
        model_depth = benchmark_cfg.get("model_query_depth_m")
        model_depth = None if model_depth is None else float(model_depth)
        overrides: Mapping[str, ContextObservationOverride] = {}
        query_text_id = None
        variant = "strict_trainval_context"
        if key == "geothermal_gradient_colombia":
            assert gradient_frame is not None and gradient_overrides is not None
            assert gradient_text_id is not None
            frame = _cap_paper_frame(gradient_frame, maximum_query_rows)
            overrides = gradient_overrides["pretrain_with_target"]
            query_text_id = gradient_text_id
            variant = "paper_range_seed42_80_20_context"
        elif key == "geolink_lithology":
            assert geolink_frame is not None and geolink_overrides is not None
            frame = _cap_paper_frame(geolink_frame, maximum_query_rows)
            overrides = geolink_overrides["pretrain_with_target"]
            variant = "paper_complete_sequence50_interval50"
        else:
            frame = load_benchmark_frame(
                spec,
                protocol,
                protocol_path,
                profile="complete",
                quick_rows=128,
                max_query_rows=maximum_query_rows,
            )
        cases.append(
            BenchmarkCase(
                key=key,
                modality=spec.modality,
                frame=frame,
                latitude=spec.latitude,
                longitude=spec.longitude,
                depth=spec.depth,
                context_modalities=context_names,
                context_overrides=overrides,
                model_query_depth_m=model_depth,
                query_row_text_id=query_text_id,
                use_recorded_context_metadata=True,
                protocol_variant=variant,
                excluded_context_modalities=exclusions,
            )
        )

    bathymetry_keys = selected_key_set & {"gebco", "seamounts", "deeps"}
    bathymetry_exclusions = target_exclusions.get(BATHYMETRY_MODALITY, [])
    bathymetry_context = (
        bathymetry_context_modalities(
            predictor,
            bathymetry_exclusions,
            "pretrain_with_target",
        )
        if bathymetry_keys
        else []
    )
    for key in ("gebco", "seamounts", "deeps"):
        if key not in selected_key_set:
            continue
        frame = bathymetry_benchmark_frame(
            key,
            shard_index=0,
            shard_count=1,
            max_gebco_rows=(maximum_query_rows if key == "gebco" else None),
            sample_seed=42,
        )
        cases.append(
            BenchmarkCase(
                key=key,
                modality=BATHYMETRY_MODALITY,
                frame=frame,
                latitude="lat",
                longitude="lon",
                depth="depth_m",
                context_modalities=bathymetry_context,
                use_recorded_context_metadata=False,
                protocol_variant="paper_test_with_trainval_target_context",
                excluded_context_modalities=bathymetry_exclusions,
            )
        )
    by_key = {case.key: case for case in cases}
    return [by_key[key] for key in CASE_ORDER if key in selected_key_set]


def build_context(
    predictor: TENPredictor,
    case: BenchmarkCase,
    frame: pd.DataFrame,
    *,
    context_query_workers: int,
) -> tuple[np.ndarray, ...]:
    target_table = predictor._table(case.modality)
    latitudes = frame[case.latitude].to_numpy(np.float64)
    longitudes = frame[case.longitude].to_numpy(np.float64)
    lookup_depths = frame[case.depth].to_numpy(np.float64)
    model_depths = (
        lookup_depths
        if case.model_query_depth_m is None
        else np.full(len(frame), case.model_query_depth_m, dtype=np.float64)
    )
    context_ids = [predictor.dataset.name_to_id[name] for name in case.context_modalities]
    overrides_by_id = {
        predictor.dataset.name_to_id[name]: override
        for name, override in case.context_overrides.items()
        if name in case.context_modalities
    }
    query_text_ids = (
        None
        if case.query_row_text_id is None
        else np.full(len(frame), case.query_row_text_id, dtype=np.int64)
    )
    return predictor._build_context(
        latitudes,
        longitudes,
        model_depths,
        target_table,
        context_ids,
        overrides_by_id,
        lookup_depths,
        return_row_metadata=case.use_recorded_context_metadata,
        query_row_text_ids=query_text_ids,
        context_query_workers=context_query_workers,
    )


def analyze_case(
    predictor: TENPredictor,
    case: BenchmarkCase,
    *,
    attention_samples: int,
    sample_seed: int,
    batch_size: int,
    context_query_workers: int,
    verify_forward: bool,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    sampled = deterministic_sample(case.frame, attention_samples, sample_seed, case.key)
    shares: list[np.ndarray] = []
    counts: list[np.ndarray] = []
    maximum_probability_difference = None
    print(
        f"[benchmark-attention] start benchmark={case.key} modality={case.modality} "
        f"pool={len(case.frame):,} sample={len(sampled):,} "
        f"context_modalities={len(case.context_modalities)}",
        flush=True,
    )
    for start in range(0, len(sampled), batch_size):
        stop = min(start + batch_size, len(sampled))
        built = build_context(
            predictor,
            case,
            sampled.iloc[start:stop],
            context_query_workers=context_query_workers,
        )
        reference = None
        if verify_forward and start == 0:
            with torch.inference_mode():
                reference = predictor._predict_pmf_built_batch(
                    case.modality,
                    predictor._table(case.modality),
                    built,
                    case.use_recorded_context_metadata,
                )
        with capture_query_attention(predictor.model) as capture:
            with torch.inference_mode():
                captured_prediction = predictor._predict_pmf_built_batch(
                    case.modality,
                    predictor._table(case.modality),
                    built,
                    case.use_recorded_context_metadata,
                )
        if reference is not None:
            maximum_probability_difference = float(
                np.max(np.abs(reference.astype(np.float64) - captured_prediction.astype(np.float64)))
            )
            if not np.allclose(reference, captured_prediction, rtol=2e-4, atol=2e-5):
                raise RuntimeError(
                    f"{case.key}: captured forward differs from ordinary forward; "
                    f"max probability difference={maximum_probability_difference:.6g}"
                )
        batch = aggregate_context_attention(
            capture.stacked(),
            built[0],
            built[1],
            modality_count=len(predictor.modalities),
        )
        shares.append(batch.context_share.astype(np.float32, copy=False))
        counts.append(batch.token_count.astype(np.int16, copy=False))
        print(
            f"[benchmark-attention] progress benchmark={case.key} "
            f"queries={stop:,}/{len(sampled):,}",
            flush=True,
        )

    context_share = np.concatenate(shares, axis=0)
    token_count = np.concatenate(counts, axis=0)
    layer_share = context_share.mean(axis=(0, 2), dtype=np.float64)
    token_denominator = token_count[:, None, None, :]
    per_token = np.divide(
        context_share,
        token_denominator,
        out=np.full_like(context_share, np.nan, dtype=np.float32),
        where=token_denominator > 0,
    )
    layer_per_token = finite_mean(per_token, axis=(0, 2))
    result = {
        "title": CASE_TITLES[case.key],
        "target_modality": case.modality,
        "protocol_variant": case.protocol_variant,
        "query_pool_rows": int(len(case.frame)),
        "sample_count": int(len(sampled)),
        "context_modalities": list(case.context_modalities),
        "excluded_context_modalities": list(case.excluded_context_modalities),
        "average_tokens_per_query": token_count.mean(axis=0, dtype=np.float64).tolist(),
        "layer_context_share": layer_share.tolist(),
        "layer_context_share_per_token": layer_per_token.tolist(),
        "all_layer_context_share": layer_share.mean(axis=0).tolist(),
        "all_layer_context_share_per_token": finite_mean(layer_per_token, axis=0).tolist(),
        "captured_vs_ordinary_max_probability_difference": maximum_probability_difference,
    }
    print(f"[benchmark-attention] done benchmark={case.key}", flush=True)
    return result, context_share, token_count


def compute_attention_results(
    args: argparse.Namespace,
    *,
    checkpoint: Path,
    config_path: Path,
    protocol_path: Path,
    selected_keys: Sequence[str],
) -> tuple[list[str], dict[str, Any], dict[str, np.ndarray], int, int]:
    """Load one predictor and analyze the selected benchmark cases."""
    config = load_config(config_path)
    protocol = load_config(protocol_path)
    audit_no_test_leakage(config)
    row_metadata = load_configured_row_metadata(
        config["model"], config["data"]["modalities"], config_path=config_path
    )
    cache_path = configured_table_cache_path(config, config_path=config_path)
    if cache_path is None:
        raise ValueError("attention evaluation requires a configured table cache")
    tables = load_table_cache(cache_path, config, row_metadata)
    predictor = TENPredictor(
        checkpoint,
        config=config_path,
        device=args.device,
        context_splits=CONTEXT_SPLITS,
        preloaded_tables=tables,
        row_metadata_resources=row_metadata,
        diagnostics=False,
    )
    cases = build_cases(
        predictor,
        config,
        protocol,
        protocol_path,
        maximum_query_rows=args.max_query_rows,
        selected_keys=selected_keys,
    )
    arrays: dict[str, np.ndarray] = {}
    results: dict[str, Any] = {}
    layer_count = head_count = 0
    for case_index, case in enumerate(cases):
        result, context_share, token_count = analyze_case(
            predictor,
            case,
            attention_samples=args.attention_samples,
            sample_seed=args.sample_seed,
            batch_size=args.batch_size,
            context_query_workers=args.context_query_workers,
            verify_forward=case_index == 0,
        )
        results[case.key] = result
        arrays[f"{case.key}__context_share"] = context_share
        arrays[f"{case.key}__token_count"] = token_count
        layer_count = int(context_share.shape[1])
        head_count = int(context_share.shape[2])
    return list(predictor.modalities), results, arrays, layer_count, head_count


def atomic_yaml(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            yaml.safe_dump(document, stream, sort_keys=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.tmp-{os.getpid()}.npz")
    try:
        np.savez_compressed(temporary, **arrays)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def result_document(
    *,
    identity: dict[str, Any],
    modalities: Sequence[str],
    results: dict[str, Any],
    arrays_output: Path,
    plot_paths: Mapping[str, Path],
    layer_count: int,
    head_count: int,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "evaluation": identity,
        "modalities": list(modalities),
        "layer_count": int(layer_count),
        "head_count": int(head_count),
        "normalization": {
            "context_share": (
                "query-to-key attention with padding and query self removed, "
                "renormalized to sum to one across real context tokens"
            ),
            "context_share_per_token": (
                "per-query context share for each modality divided by that "
                "modality's real context-token count before averaging"
            ),
        },
        "arrays": str(arrays_output),
        "plots": {name: str(path) for name, path in plot_paths.items()},
        "results": results,
    }


def launch_spatial_service(config: dict[str, Any], config_path: Path):
    if (
        normalize_spatial_index_config(config["data"])["backend"]
        != "node_local_service"
        or os.environ.get(SOCKET_ENV)
    ):
        return None
    service = launch_configured_node_local_service(config, config_path, local_rank=0)
    assert service is not None
    settings = normalize_spatial_index_config(config["data"])
    status = service.wait_ready(settings["startup_timeout_seconds"])
    print(
        f"[benchmark-attention] node-local spatial index ready "
        f"indexes={status['indexes']} pid={status['pid']}",
        flush=True,
    )
    return service


def run_multi_gpu(
    args: argparse.Namespace,
    *,
    devices: Sequence[str],
    checkpoint: Path,
    config_path: Path,
    protocol_path: Path,
    identity: dict[str, Any],
    output: Path,
    arrays_output: Path,
    plot_paths: Mapping[str, Path],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    if len(devices) != len(CASE_ORDER):
        raise ValueError(
            f"multi-GPU attention evaluation requires {len(CASE_ORDER)} devices "
            f"(one per benchmark), got {len(devices)}"
        )
    config = load_config(config_path)
    service = launch_spatial_service(config, config_path)
    try:
        with TemporaryDirectory(prefix="bigbase4-attention-workers-") as temporary_name:
            temporary = Path(temporary_name)
            processes: list[tuple[str, str, subprocess.Popen]] = []
            for key, device in zip(CASE_ORDER, devices, strict=True):
                worker_yaml = temporary / f"{key}.yaml"
                worker_npz = temporary / f"{key}.npz"
                command = [
                    sys.executable,
                    "-m",
                    "evaluations.evaluate_bigbase4_benchmark_attention",
                    "--run-dir",
                    str(args.run_dir),
                    "--checkpoint",
                    str(checkpoint),
                    "--config",
                    str(config_path),
                    "--protocol",
                    str(protocol_path),
                    "--output",
                    str(worker_yaml),
                    "--arrays-output",
                    str(worker_npz),
                    "--device",
                    "cuda",
                    "--attention-samples",
                    str(args.attention_samples),
                    "--sample-seed",
                    str(args.sample_seed),
                    "--batch-size",
                    str(args.batch_size),
                    "--context-query-workers",
                    str(args.context_query_workers),
                    "--max-query-rows",
                    str(args.max_query_rows),
                    "--worker-case",
                    key,
                    "--force",
                ]
                environment = os.environ.copy()
                environment["CUDA_VISIBLE_DEVICES"] = device
                print(
                    f"[benchmark-attention] launch benchmark={key} gpu={device}",
                    flush=True,
                )
                processes.append(
                    (
                        key,
                        device,
                        subprocess.Popen(command, cwd=ROOT, env=environment),
                    )
                )
            failures = []
            for key, device, process in processes:
                status = process.wait()
                if status:
                    failures.append((key, device, status))
                else:
                    print(
                        f"[benchmark-attention] completed benchmark={key} gpu={device}",
                        flush=True,
                    )
            if failures:
                raise RuntimeError(f"attention GPU workers failed: {failures}")

            modalities = None
            results: dict[str, Any] = {}
            arrays: dict[str, np.ndarray] = {}
            layer_count = head_count = None
            for key in CASE_ORDER:
                worker_yaml = temporary / f"{key}.yaml"
                worker_npz = temporary / f"{key}.npz"
                with worker_yaml.open("r", encoding="utf-8") as stream:
                    partial = yaml.safe_load(stream)
                if modalities is None:
                    modalities = partial["modalities"]
                    layer_count = int(partial["layer_count"])
                    head_count = int(partial["head_count"])
                elif partial["modalities"] != modalities:
                    raise RuntimeError("attention workers used different modality catalogs")
                results[key] = partial["results"][key]
                with np.load(worker_npz, allow_pickle=False) as archive:
                    arrays.update({name: archive[name] for name in archive.files})
            assert modalities is not None and layer_count is not None and head_count is not None
            document = result_document(
                identity=identity,
                modalities=modalities,
                results=results,
                arrays_output=arrays_output,
                plot_paths=plot_paths,
                layer_count=layer_count,
                head_count=head_count,
            )
            atomic_npz(arrays_output, arrays)
            atomic_yaml(output, document)
            print(f"[benchmark-attention] wrote {arrays_output}", flush=True)
            print(f"[benchmark-attention] wrote {output}", flush=True)
            return document, arrays
    finally:
        if service is not None:
            service.close()


def selected_modalities(
    score: np.ndarray,
    target_index: int,
    top_k: int,
) -> list[int]:
    score = np.asarray(score, dtype=np.float64)
    ranking_score = np.where(np.isfinite(score), score, -np.inf)
    ranking = np.argsort(-ranking_score, kind="stable")
    selected = ranking[:top_k].tolist()
    if target_index not in selected:
        selected[-1] = target_index
    return sorted(
        set(selected),
        key=lambda index: -float(ranking_score[index]),
    )


def display_values(
    context_share: np.ndarray,
    token_count: np.ndarray,
    selected: Sequence[int],
    *,
    per_token: bool,
) -> tuple[np.ndarray, np.ndarray]:
    # Input share: [query, layer, head, modality].
    selected = list(selected)
    omitted = np.ones(context_share.shape[-1], dtype=bool)
    omitted[selected] = False
    selected_share = context_share[..., selected]
    if per_token:
        denominator = token_count[:, None, None, selected]
        selected_values = np.divide(
            selected_share,
            denominator,
            out=np.full_like(selected_share, np.nan),
            where=denominator > 0,
        )
        other_share = context_share[..., omitted].sum(axis=-1)
        other_count = token_count[:, omitted].sum(axis=-1)[:, None, None]
        other_values = np.divide(
            other_share,
            other_count,
            out=np.full_like(other_share, np.nan),
            where=other_count > 0,
        )[..., None]
        values = np.concatenate([selected_values, other_values], axis=-1)
        layer = finite_mean(values, axis=(0, 2)) * 100.0
    else:
        other_values = context_share[..., omitted].sum(axis=-1, keepdims=True)
        values = np.concatenate([selected_share, other_values], axis=-1)
        layer = values.mean(axis=(0, 2), dtype=np.float64) * 100.0
    return layer, finite_mean(layer, axis=0)


def short_label(name: str, *, target: bool = False) -> str:
    label = name.replace("_", " ")
    if target:
        label += " (target)"
    return "\n".join(textwrap.wrap(label, width=18))


def plot_metric(
    document: dict[str, Any],
    arrays: Mapping[str, np.ndarray],
    *,
    output: Path,
    average_output: Path,
    top_k: int,
    per_token: bool,
    dpi: int,
) -> None:
    modalities = document["modalities"]
    layer_panels: list[tuple[str, np.ndarray, list[str]]] = []
    average_panels: list[tuple[str, np.ndarray, list[str]]] = []
    for key in CASE_ORDER:
        result = document["results"][key]
        share = arrays[f"{key}__context_share"]
        count = arrays[f"{key}__token_count"]
        target_index = modalities.index(result["target_modality"])
        if per_token:
            denominator = count[:, None, None, :]
            per_token_score = np.divide(
                share,
                denominator,
                out=np.full_like(share, np.nan),
                where=denominator > 0,
            )
            ranking_score = finite_mean(per_token_score, axis=(0, 1, 2))
        else:
            ranking_score = share.mean(axis=(0, 1, 2), dtype=np.float64)
        selected = selected_modalities(ranking_score, target_index, top_k)
        layer, average = display_values(
            share,
            count,
            selected,
            per_token=per_token,
        )
        labels = [
            short_label(modalities[index], target=index == target_index)
            for index in selected
        ] + ["Other"]
        layer_panels.append((result["title"], layer, labels))
        average_panels.append((result["title"], average, labels))

    finite = np.concatenate([values[np.isfinite(values)] for _, values, _ in layer_panels])
    vmax = max(float(np.percentile(finite, 99)), 1.0e-6)
    figure, axes = plt.subplots(3, 3, figsize=(24, 18), constrained_layout=True)
    image = None
    for axis, (title, values, labels) in zip(axes.ravel(), layer_panels, strict=False):
        image = axis.imshow(values, aspect="auto", cmap="viridis", vmin=0.0, vmax=vmax)
        axis.set_title(title, fontsize=13, fontweight="bold")
        axis.set_xticks(np.arange(len(labels)), labels, rotation=48, ha="right", fontsize=8)
        axis.set_yticks(np.arange(values.shape[0]), [f"L{i + 1}" for i in range(values.shape[0])])
        axis.tick_params(length=0)
    axes.ravel()[-1].axis("off")
    assert image is not None
    colorbar = figure.colorbar(image, ax=axes.ravel().tolist(), shrink=0.72, pad=0.015)
    colorbar.set_label(
        "Context attention share per token (percentage points/token)"
        if per_token
        else "Context attention share (%)",
        fontsize=12,
    )
    figure.suptitle(
        "BigBase4 v02: Layer-by-layer Context Attention per Token"
        if per_token
        else "BigBase4 v02: Layer-by-layer Context Attention Share",
        fontsize=22,
        fontweight="bold",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(figure)

    figure, axes = plt.subplots(3, 3, figsize=(20, 17), constrained_layout=True)
    for axis, (title, values, labels) in zip(axes.ravel(), average_panels, strict=False):
        order = np.arange(len(values))[::-1]
        axis.barh(order, values, color="#188d74")
        axis.set_yticks(order, labels, fontsize=8)
        axis.set_title(title, fontsize=13, fontweight="bold")
        axis.grid(axis="x", linestyle="--", alpha=0.3)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_xlabel(
            "Mean context share per token\n(percentage points/token)"
            if per_token
            else "Mean context attention share (%)"
        )
    axes.ravel()[-1].axis("off")
    figure.suptitle(
        "BigBase4 v02: Context Attention per Token Averaged Across All Layers"
        if per_token
        else "BigBase4 v02: Context Attention Share Averaged Across All Layers",
        fontsize=21,
        fontweight="bold",
    )
    figure.savefig(average_output, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(f"[benchmark-attention] wrote {output}", flush=True)
    print(f"[benchmark-attention] wrote {average_output}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--arrays-output", type=Path)
    parser.add_argument("--plot-prefix", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--devices",
        default="0,1,2,3,4,5,6,7",
        help="Comma-separated GPU IDs; the default assigns one benchmark to each GPU.",
    )
    parser.add_argument("--attention-samples", type=int, default=128)
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--context-query-workers", type=int, default=1)
    parser.add_argument("--max-query-rows", type=int, default=1_000_000)
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--if-needed", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--worker-case", choices=CASE_ORDER, help=argparse.SUPPRESS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.attention_samples < 1 or args.batch_size < 1 or args.max_query_rows < 1:
        raise ValueError("sample, batch, and maximum-query-row counts must be positive")
    if args.top_k < 1:
        raise ValueError("--top-k must be positive")
    run_dir = resolve(args.run_dir)
    checkpoint = resolve(args.checkpoint) if args.checkpoint else run_dir / "best.pt"
    config_path = resolve(args.config) if args.config else run_dir / "config.yaml"
    protocol_path = resolve(args.protocol)
    output = resolve(args.output) if args.output else run_dir / "benchmark_attention.best.yaml"
    arrays_output = (
        resolve(args.arrays_output)
        if args.arrays_output
        else run_dir / "benchmark_attention.best.npz"
    )
    plot_prefix = (
        resolve(args.plot_prefix)
        if args.plot_prefix
        else ROOT / "plots" / "bigbase4" / f"{run_dir.name}_benchmark_attention"
    )
    plot_paths = {
        "context_share_layers": plot_prefix.with_name(plot_prefix.name + "_context_share_layers.png"),
        "context_share_average": plot_prefix.with_name(plot_prefix.name + "_context_share_all_layers.png"),
        "per_token_layers": plot_prefix.with_name(plot_prefix.name + "_context_share_per_token_layers.png"),
        "per_token_average": plot_prefix.with_name(plot_prefix.name + "_context_share_per_token_all_layers.png"),
    }

    identity = {
        "schema_version": SCHEMA_VERSION,
        "checkpoint": path_identity(checkpoint),
        "config": path_identity(config_path),
        "protocol": path_identity(protocol_path),
        "attention_samples": args.attention_samples,
        "sample_seed": args.sample_seed,
        "maximum_query_rows": args.max_query_rows,
        "context_mode": "pretrain_with_target",
        "context_splits": list(CONTEXT_SPLITS),
    }
    devices = [item.strip() for item in args.devices.split(",") if item.strip()]
    document = None
    arrays = None
    if not args.force and output.is_file() and arrays_output.is_file():
        try:
            with output.open("r", encoding="utf-8") as stream:
                candidate = yaml.safe_load(stream)
            if candidate.get("evaluation") == identity:
                document = candidate
                with np.load(arrays_output, allow_pickle=False) as archive:
                    arrays = {name: archive[name] for name in archive.files}
                print(f"[benchmark-attention] reused {output}", flush=True)
        except (OSError, ValueError, yaml.YAMLError, AttributeError):
            document = arrays = None
    requested_plot_settings = {"top_k": int(args.top_k), "dpi": int(args.dpi)}
    if (
        args.if_needed
        and document is not None
        and document.get("plot_settings") == requested_plot_settings
        and all(path.is_file() for path in plot_paths.values())
    ):
        print("[benchmark-attention] metrics and plots are current", flush=True)
        return
    if args.plot_only and (document is None or arrays is None):
        raise FileNotFoundError("--plot-only requires current YAML and NPZ outputs")

    if document is None or arrays is None:
        if args.worker_case is None and len(devices) > 1:
            document, arrays = run_multi_gpu(
                args,
                devices=devices,
                checkpoint=checkpoint,
                config_path=config_path,
                protocol_path=protocol_path,
                identity=identity,
                output=output,
                arrays_output=arrays_output,
                plot_paths=plot_paths,
            )
        else:
            config = load_config(config_path)
            service = launch_spatial_service(config, config_path)
            try:
                selected_keys = (
                    (args.worker_case,) if args.worker_case is not None else CASE_ORDER
                )
                modalities, results, arrays, layer_count, head_count = (
                    compute_attention_results(
                        args,
                        checkpoint=checkpoint,
                        config_path=config_path,
                        protocol_path=protocol_path,
                        selected_keys=selected_keys,
                    )
                )
                document = result_document(
                    identity=identity,
                    modalities=modalities,
                    results=results,
                    arrays_output=arrays_output,
                    plot_paths=plot_paths,
                    layer_count=layer_count,
                    head_count=head_count,
                )
                atomic_npz(arrays_output, arrays)
                atomic_yaml(output, document)
                print(f"[benchmark-attention] wrote {arrays_output}", flush=True)
                print(f"[benchmark-attention] wrote {output}", flush=True)
            finally:
                if service is not None:
                    service.close()

    assert document is not None and arrays is not None
    if args.worker_case is not None:
        return
    plot_metric(
        document,
        arrays,
        output=plot_paths["context_share_layers"],
        average_output=plot_paths["context_share_average"],
        top_k=args.top_k,
        per_token=False,
        dpi=args.dpi,
    )
    plot_metric(
        document,
        arrays,
        output=plot_paths["per_token_layers"],
        average_output=plot_paths["per_token_average"],
        top_k=args.top_k,
        per_token=True,
        dpi=args.dpi,
    )
    document["plot_settings"] = requested_plot_settings
    atomic_yaml(output, document)


if __name__ == "__main__":
    main()
