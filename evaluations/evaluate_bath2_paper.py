"""Evaluate Bath2 on the exact Sandwell et al. workshop test tables.

The primary, apples-to-apples protocol excludes ship-sounding target context,
matching paper models that predict from gridded covariates.  A supplemental
protocol permits context from training/validation soundings only.  The paper's
GEBCO, seamount, and deeps query rows are never inserted into context.
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from typing import Any, Sequence

os.environ.setdefault("MPLCONFIGDIR", "/tmp/ten-matplotlib")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import yaml

from evaluations.evaluate_bigbase2_benchmarks import configured_target_context_exclusions
from modality_catalog import load_configured_row_metadata
from plotting.inference import TENPredictor
from spatial_index_service import (
    BACKEND_NODE_LOCAL,
    SOCKET_ENV,
    launch_configured_node_local_service,
    normalize_spatial_index_config,
)
from table_cache import configured_table_cache_path, load_table_cache, table_cache_array_summary
from train import load_config
from value_codecs import ContinuousBinCodec


ROOT = Path(__file__).resolve().parents[1]
TARGET_MODALITY = "swot_workshop_bathymetry"
CONTEXT_MODES = ("pretrain_no_target", "pretrain_with_target")
BENCHMARKS = {
    "gebco": (
        Path("data/benchmarks/bath2/paper1_gebco_test_ge4km.parquet"),
        5_466_518,
    ),
    "seamounts": (Path("data/benchmarks/bath2/paper1_seamount_test.parquet"), 9_292),
    "deeps": (Path("data/benchmarks/bath2/paper1_deeps_test.parquet"), 1_112),
}
PAPER_DOI = "10.1029/2025JB032798"
SCHEMA_VERSION = 2

# Table 4 of Sandwell et al. (2026).  The table reports no seamount P60 for the
# two older V32 models; it does report that statistic for the five new models.
PAPER_RESULTS = {
    "NET_V32": {
        "gebco": (33.0, 165.0, 124.0), "seamounts": (-260.0, 336.0, None), "deeps": (301.0, 284.0, 517.0)
    },
    "DNN_V32": {
        "gebco": (22.2, 160.0, 107.0), "seamounts": (-465.0, 357.0, None), "deeps": (380.0, 308.0, 616.0)
    },
    "UON_DNN": {
        "gebco": (13.5, 125.0, 84.0), "seamounts": (-19.2, 167.0, 90.0), "deeps": (90.4, 179.0, 210.0)
    },
    "NRL_CNN": {
        "gebco": (14.0, 127.0, 79.0), "seamounts": (-35.2, 215.0, 92.0), "deeps": (92.4, 185.0, 219.0)
    },
    "DTU_DKL": {
        "gebco": (18.6, 132.0, 84.0), "seamounts": (13.7, 212.0, 118.0), "deeps": (111.0, 206.0, 208.0)
    },
    "DTU_DNN": {
        "gebco": (13.2, 133.0, 84.0), "seamounts": (-26.3, 222.0, 120.0), "deeps": (114.0, 193.0, 238.0)
    },
    "SIO_DNN": {
        "gebco": (14.2, 129.0, 83.0), "seamounts": (-47.1, 239.0, 114.0), "deeps": (131.0, 196.0, 271.0)
    },
}


def resolve(path: Path) -> Path:
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def file_identity(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {"path": str(path), "size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}


def benchmark_frame(
    name: str,
    *,
    shard_index: int,
    shard_count: int,
    max_gebco_rows: int | None = None,
    sample_seed: int = 42,
) -> pd.DataFrame:
    relative, expected_rows = BENCHMARKS[name]
    path = resolve(relative)
    parquet = pq.ParquetFile(path)
    if parquet.metadata.num_rows != expected_rows:
        raise ValueError(f"{path}: rows={parquet.metadata.num_rows:,}; expected={expected_rows:,}")
    frame = pd.read_parquet(path, columns=["lat", "lon", "depth_m", "bathymetry_m"])
    effective_rows = expected_rows
    if name == "gebco" and max_gebco_rows is not None and max_gebco_rows < expected_rows:
        if max_gebco_rows < 1:
            raise ValueError("max GEBCO rows must be positive")
        rng = np.random.default_rng(sample_seed)
        sampled = np.sort(rng.choice(expected_rows, size=max_gebco_rows, replace=False))
        frame = frame.iloc[sampled].reset_index(drop=True)
        effective_rows = max_gebco_rows
    # Deterministic striding makes every shard differ in size by at most one row.
    frame = frame.iloc[shard_index::shard_count].reset_index(drop=True)
    if len(frame) not in {
        effective_rows // shard_count,
        math.ceil(effective_rows / shard_count),
    }:
        raise RuntimeError(f"uneven {name} shard: {len(frame):,} rows")
    return frame


def audit_no_test_leakage(config: dict[str, Any]) -> None:
    benchmark_root = resolve(Path("data/benchmarks/bath2"))
    sources = []
    for spec in config["data"]["modalities"]:
        source = resolve(Path(spec["path"]))
        sources.append(source)
        if source == benchmark_root or benchmark_root in source.parents:
            raise ValueError(f"paper test data appears in model config: {source}")
    expected_target = resolve(Path("data/parquet/swot_workshop_bathymetry_AI_ready.parquet"))
    target_specs = [spec for spec in config["data"]["modalities"] if spec["name"] == TARGET_MODALITY]
    if len(target_specs) != 1 or resolve(Path(target_specs[0]["path"])) != expected_target:
        raise ValueError("checkpoint target is not the workshop training-soundings parquet")
    configured_queries = config["data"].get("query_modalities")
    if configured_queries is not None and TARGET_MODALITY not in configured_queries:
        raise ValueError(f"checkpoint does not train/query {TARGET_MODALITY}")


def context_modalities(predictor: TENPredictor, exclusions: Sequence[str], mode: str) -> list[str]:
    blocked = set(exclusions)
    if mode == "pretrain_no_target":
        blocked.add(TARGET_MODALITY)
    selected = [name for name in predictor.modalities if name not in blocked]
    if not selected:
        raise ValueError(f"{mode}: no context modalities remain")
    return selected


def pit_values(
    probabilities: np.ndarray,
    observed: np.ndarray,
    codec: ContinuousBinCodec,
) -> np.ndarray:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    observed = np.asarray(observed, dtype=np.float64)
    encoded = (observed - float(codec.value_mean)) / float(codec.value_std)
    bin_ids = np.searchsorted(codec.bin_edges[1:-1], encoded, side="right")
    bin_ids = np.clip(bin_ids, 0, codec.num_classes - 1).astype(np.int64)
    cumulative = np.cumsum(probabilities, axis=1)
    rows = np.arange(observed.size)
    before = np.zeros(observed.size, dtype=np.float64)
    has_previous = bin_ids > 0
    before[has_previous] = cumulative[
        rows[has_previous], bin_ids[has_previous] - 1
    ]
    lower = np.asarray(codec.bin_edges[bin_ids], dtype=np.float64)
    upper = np.asarray(codec.bin_edges[bin_ids + 1], dtype=np.float64)
    width = upper - lower
    within_bin = np.divide(
        encoded - lower,
        width,
        out=np.full_like(encoded, 0.5, dtype=np.float64),
        where=np.isfinite(width) & (width > 0.0),
    )
    within_bin = np.clip(within_bin, 0.0, 1.0)
    return np.clip(
        before + probabilities[rows, bin_ids] * within_bin,
        0.0,
        1.0,
    )


def ks_statistic(values: np.ndarray) -> float | None:
    values = np.asarray(values, dtype=np.float64)
    empirical = np.sort(np.clip(values[np.isfinite(values)], 0.0, 1.0))
    count = empirical.size
    if count == 0:
        return None
    cdf_upper = np.arange(1, count + 1, dtype=np.float64) / count
    cdf_lower = np.arange(0, count, dtype=np.float64) / count
    return float(
        np.max(np.maximum(cdf_upper - empirical, empirical - cdf_lower))
    )


def predict_residuals_and_pit(
    predictor: TENPredictor,
    frame: pd.DataFrame,
    *,
    benchmark: str,
    mode: str,
    exclusions: Sequence[str],
    batch_size: int,
    context_build_batch_size: int,
    context_query_workers: int,
    chunk_rows: int,
    context_overrides=None,
) -> tuple[np.ndarray, np.ndarray]:
    table = predictor._table(TARGET_MODALITY)
    if not isinstance(table.codec, ContinuousBinCodec):
        raise TypeError(f"{TARGET_MODALITY} must have a continuous codec")
    contexts = context_modalities(predictor, exclusions, mode)
    output = np.empty(len(frame), dtype=np.float64)
    pits = np.empty(len(frame), dtype=np.float64)
    started = time.perf_counter()
    print(
        f"[bath2-eval] start benchmark={benchmark} mode={mode} rows={len(frame):,} "
        f"context_modalities={len(contexts)}",
        flush=True,
    )
    for start in range(0, len(frame), chunk_rows):
        stop = min(start + chunk_rows, len(frame))
        chunk = frame.iloc[start:stop]
        prediction = predictor.predict_points(
            TARGET_MODALITY,
            chunk["lat"].to_numpy(np.float64),
            chunk["lon"].to_numpy(np.float64),
            chunk["depth_m"].to_numpy(np.float64),
            context_modalities=contexts,
            context_overrides=context_overrides,
            context_lookup_depths_m=chunk["depth_m"].to_numpy(np.float64),
            batch_size=batch_size,
            context_build_batch_size=context_build_batch_size,
            prefetch_context=True,
            context_query_workers=context_query_workers,
        )
        probabilities = np.asarray(prediction.probabilities, dtype=np.float64)
        predicted = probabilities @ table.codec.bin_centers.astype(np.float64)
        observed = chunk["bathymetry_m"].to_numpy(np.float64)
        # Match the paper's sign convention: observed minus predicted.
        output[start:stop] = observed - predicted
        pits[start:stop] = pit_values(probabilities, observed, table.codec)
        elapsed = max(time.perf_counter() - started, 1.0e-9)
        rate = stop / elapsed
        print(
            f"[bath2-eval] progress benchmark={benchmark} mode={mode} "
            f"rows={stop:,}/{len(frame):,} rate={rate:,.0f}/s "
            f"eta={(len(frame) - stop) / max(rate, 1.0e-9) / 60:.1f}m",
            flush=True,
        )
    return output, pits


def summarize(residuals: np.ndarray, pits: np.ndarray) -> dict[str, Any]:
    residuals = np.asarray(residuals, dtype=np.float64)
    absolute = np.abs(residuals)
    return {
        "count": int(len(residuals)),
        "mu_observed_minus_predicted_m": float(np.mean(residuals)),
        "sigma_residual_m": float(np.std(residuals, ddof=0)),
        "p60_absolute_residual_m": float(np.quantile(absolute, 0.60)),
        "mae_m": float(np.mean(absolute)),
        "rmse_m": float(np.sqrt(np.mean(np.square(residuals)))),
        "ks_statistic": ks_statistic(pits),
    }


def atomic_yaml(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            yaml.safe_dump(document, stream, sort_keys=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def plot_results(document: dict[str, Any], output: Path, *, dpi: int) -> None:
    model_names = list(PAPER_RESULTS) + ["TEN Bath2"]
    colors = ["#b0bec5"] * len(PAPER_RESULTS) + ["#087f8c"]
    titles = {
        "gebco": "Held-out GEBCO soundings (>=4 km)",
        "seamounts": "Seamount summits",
        "deeps": "Ocean deeps",
    }
    figure, axes = plt.subplots(1, 3, figsize=(17.5, 7.2), constrained_layout=True)
    ten = document["results"]
    for axis, benchmark in zip(axes, BENCHMARKS):
        sigma = [PAPER_RESULTS[name][benchmark][1] for name in PAPER_RESULTS]
        p60 = [PAPER_RESULTS[name][benchmark][2] for name in PAPER_RESULTS]
        mu = [PAPER_RESULTS[name][benchmark][0] for name in PAPER_RESULTS]
        metrics = ten[benchmark]["pretrain_no_target"]
        sigma.append(metrics["sigma_residual_m"])
        p60.append(metrics["p60_absolute_residual_m"])
        mu.append(metrics["mu_observed_minus_predicted_m"])
        positions = np.arange(len(model_names))
        width = 0.37
        axis.barh(positions - width / 2, sigma, height=width, color=colors, alpha=0.95, label="σ")
        if any(value is not None for value in p60[:-1]):
            plotted_p60 = [np.nan if value is None else value for value in p60]
            axis.barh(positions + width / 2, plotted_p60, height=width, color=colors, alpha=0.45, hatch="//", label="P60 |error|")
        axis.set_yticks(positions, model_names)
        axis.invert_yaxis()
        axis.set_title(titles[benchmark], loc="left", fontweight="bold")
        axis.set_xlabel("Error statistic (m) — lower is better")
        axis.grid(axis="x", color="#e0e0e0", linewidth=0.7)
        axis.set_axisbelow(True)
        maximum = max(sigma + [value for value in p60 if value is not None])
        axis.set_xlim(0, maximum * 1.31)
        for y, (s, mean) in enumerate(zip(sigma, mu)):
            axis.text(s + maximum * 0.025, y - width / 2, f"μ={mean:,.1f}", va="center", fontsize=8.5, color="#37474f")
        axis.legend(loc="lower right", frameon=False)
    figure.suptitle("Bath2 versus Sandwell et al. workshop models", fontsize=18, fontweight="bold")
    figure.text(
        0.5,
        -0.01,
        "TEN shown without target-sounding context (direct comparison). μ = observed − predicted; all released test rows used.",
        ha="center",
        fontsize=10.5,
        color="#455a64",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(figure)
    print(f"[bath2-eval] wrote plot {output}", flush=True)


def aggregate_shards(paths: Sequence[Path], *, output: Path, plot_output: Path, devices: Sequence[str], dpi: int, no_plot: bool) -> None:
    documents = [yaml.safe_load(path.read_text(encoding="utf-8")) for path in paths]
    shard_arrays = []
    for path in paths:
        with np.load(path.with_suffix(".npz")) as archive:
            shard_arrays.append({key: archive[key].copy() for key in archive.files})
    identities = [document["evaluation"] for document in documents]
    if any(identity != identities[0] for identity in identities[1:]):
        raise ValueError("worker evaluation identities differ")
    results: dict[str, dict[str, Any]] = {}
    for benchmark in BENCHMARKS:
        results[benchmark] = {}
        for mode in CONTEXT_MODES:
            residuals = np.concatenate([
                arrays[f"{benchmark}__{mode}__residuals"]
                for arrays in shard_arrays
            ])
            pits = np.concatenate([
                arrays[f"{benchmark}__{mode}__pit"]
                for arrays in shard_arrays
            ])
            results[benchmark][mode] = summarize(residuals, pits)
    document = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "evaluation": identities[0],
        "execution": {
            "devices": list(devices),
            "worker_count": len(devices),
            "partition": "deterministic_strided_rows_for_every_benchmark",
            "max_shard_row_imbalance": 1,
        },
        "paper_reference": {"doi": PAPER_DOI, "table": 4, "models": PAPER_RESULTS},
        "results": results,
    }
    atomic_yaml(output, document)
    print(f"[bath2-eval] aggregated {len(paths)} even GPU shards into {output}", flush=True)
    if not no_plot:
        plot_results(document, plot_output, dpi=dpi)


def run_multi_gpu(args: argparse.Namespace, *, output: Path, plot_output: Path, devices: Sequence[str]) -> None:
    with TemporaryDirectory(prefix="bath2-paper-shards-") as temporary:
        directory = Path(temporary)
        active: list[tuple[subprocess.Popen[str], Any, Path, Path]] = []
        for index, device in enumerate(devices):
            shard_output = directory / f"shard-{index}.yaml"
            shard_log = directory / f"shard-{index}.log"
            command = [
                sys.executable, "-m", "evaluations.evaluate_bath2_paper",
                "--run-dir", str(args.run_dir), "--device", "cuda", "--output", str(shard_output),
                "--worker", "--no-plot", "--shard-index", str(index), "--shard-count", str(len(devices)),
                "--batch-size", str(args.batch_size), "--context-build-batch-size", str(args.context_build_batch_size),
                "--context-query-workers", str(args.context_query_workers), "--chunk-rows", str(args.chunk_rows),
                "--gebco-sample-seed", str(args.gebco_sample_seed),
            ]
            if args.max_gebco_rows is not None:
                command.extend(("--max-gebco-rows", str(args.max_gebco_rows)))
            if args.checkpoint is not None:
                command.extend(("--checkpoint", str(args.checkpoint)))
            if args.config is not None:
                command.extend(("--config", str(args.config)))
            command.append("--node-local-spatial-index")
            environment = os.environ.copy()
            environment["CUDA_VISIBLE_DEVICES"] = str(device)
            stream = shard_log.open("w", encoding="utf-8")
            process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT, text=True)
            active.append((process, stream, shard_output, shard_log))
        print(f"[bath2-eval] launched {len(active)} even GPU shards on devices={','.join(devices)}", flush=True)
        failed: list[tuple[int, Path]] = []
        while active:
            remaining = []
            for process, stream, shard_output, shard_log in active:
                status = process.poll()
                if status is None:
                    remaining.append((process, stream, shard_output, shard_log))
                else:
                    stream.close()
                    if status:
                        failed.append((status, shard_log))
                    else:
                        print(f"[bath2-eval] completed {shard_output.name}", flush=True)
            active = remaining
            if active:
                time.sleep(1.0)
        if failed:
            status, log = failed[0]
            tail = log.read_text(encoding="utf-8", errors="replace")[-10_000:]
            raise RuntimeError(f"GPU shard failed with status {status}: {log}\n{tail}")
        paths = [directory / f"shard-{index}.yaml" for index in range(len(devices))]
        aggregate_shards(paths, output=output, plot_output=plot_output, devices=devices, dpi=args.plot_dpi, no_plot=args.no_plot)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/bath2/v01_swot_workshop_bathymetry"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--plot-output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--devices", help="Comma-separated CUDA device IDs for even row shards")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--context-build-batch-size", type=int, default=1024)
    parser.add_argument("--context-query-workers", type=int, default=1)
    parser.add_argument("--chunk-rows", type=int, default=65_536)
    parser.add_argument(
        "--max-gebco-rows",
        type=int,
        help="Evaluate a deterministic random subset of at most this many GEBCO rows",
    )
    parser.add_argument("--gebco-sample-seed", type=int, default=42)
    parser.add_argument("--plot-dpi", type=int, default=180)
    parser.add_argument("--if-needed", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--node-local-spatial-index",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--shard-index", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--shard-count", type=int, default=1, help=argparse.SUPPRESS)
    args = parser.parse_args()

    run_dir = resolve(args.run_dir)
    checkpoint = resolve(args.checkpoint) if args.checkpoint else run_dir / "best.pt"
    config_path = resolve(args.config) if args.config else run_dir / "config.yaml"
    output = resolve(args.output) if args.output else run_dir / "paper_bathymetry_metrics.best.yaml"
    plot_output = resolve(args.plot_output) if args.plot_output else run_dir / "paper_bathymetry_comparison.best.png"
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    config = load_config(config_path)
    audit_no_test_leakage(config)
    full_gebco_rows = BENCHMARKS["gebco"][1]
    evaluated_gebco_rows = min(
        args.max_gebco_rows if args.max_gebco_rows is not None else full_gebco_rows,
        full_gebco_rows,
    )
    if evaluated_gebco_rows < 1:
        raise ValueError("max GEBCO rows must be positive")
    identity = {
        "schema_version": SCHEMA_VERSION,
        "checkpoint": file_identity(checkpoint) if checkpoint.is_file() else str(checkpoint),
        "config": file_identity(config_path),
        "benchmarks": {name: file_identity(resolve(path)) for name, (path, _) in BENCHMARKS.items()},
        "target_modality": TARGET_MODALITY,
        "context_splits": ["train", "val"],
        "primary_protocol": "pretrain_no_target",
        "residual_sign": "observed_minus_predicted",
        "calibration": {
            "metric": "one_sample_kolmogorov_smirnov_statistic",
            "reference_distribution": "uniform_0_1",
            "pit": "piecewise_uniform_within_the_observed_quantization_bin",
            "aggregation": "exact_over_all_evaluated_rows",
        },
        "paper_doi": PAPER_DOI,
        "gebco_sampling": {
            "method": (
                "numpy_default_rng_choice_without_replacement_sorted"
                if evaluated_gebco_rows < full_gebco_rows
                else "all_rows"
            ),
            "seed": int(args.gebco_sample_seed),
            "source_rows": int(full_gebco_rows),
            "evaluated_rows": int(evaluated_gebco_rows),
        },
    }
    if args.if_needed and output.is_file() and not args.force and not args.worker:
        cached = yaml.safe_load(output.read_text(encoding="utf-8"))
        if isinstance(cached, dict) and cached.get("evaluation") == identity:
            print(f"[bath2-eval] current cached metrics: {output}", flush=True)
            if not args.no_plot:
                plot_results(cached, plot_output, dpi=args.plot_dpi)
            return
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    devices = [item.strip() for item in (args.devices or "").split(",") if item.strip()]
    if devices and not args.worker:
        spatial_service = None
        if not os.environ.get(SOCKET_ENV):
            service_config = copy.deepcopy(config)
            spatial_settings = dict(
                service_config["data"].get("spatial_index") or {}
            )
            spatial_settings["backend"] = BACKEND_NODE_LOCAL
            service_config["data"]["spatial_index"] = spatial_settings
            spatial_service = launch_configured_node_local_service(
                service_config,
                config_path,
                local_rank=0,
                context_specs_override=(("block", ("train", "val")),),
            )
            assert spatial_service is not None
            settings = normalize_spatial_index_config(service_config["data"])
            status = spatial_service.wait_ready(settings["startup_timeout_seconds"])
            print(
                f"[bath2-eval] node-local spatial index ready indexes={status['indexes']} "
                f"pid={status['pid']}",
                flush=True,
            )
        try:
            run_multi_gpu(args, output=output, plot_output=plot_output, devices=devices)
        finally:
            if spatial_service is not None:
                spatial_service.close()
        return
    if not (0 <= args.shard_index < args.shard_count):
        raise ValueError("invalid shard index/count")

    row_metadata = load_configured_row_metadata(config["model"], config["data"]["modalities"], config_path=config_path)
    cache_path = configured_table_cache_path(config, config_path=config_path)
    if cache_path is None:
        raise ValueError("Bath2 paper evaluation requires a table cache")
    tables = load_table_cache(cache_path, config, row_metadata)
    summary = table_cache_array_summary(tables)
    print(f"[bath2-eval] table cache={cache_path} mmap_gib={summary['mmap_bytes'] / 1024**3:.3f}", flush=True)
    predictor = TENPredictor(
        checkpoint,
        config=config_path,
        device=args.device,
        context_splits=["train", "val"],
        preloaded_tables=tables,
        row_metadata_resources=row_metadata,
        diagnostics=False,
        spatial_index_backend=(
            BACKEND_NODE_LOCAL if args.node_local_spatial_index else None
        ),
    )
    exclusions = configured_target_context_exclusions(config).get(TARGET_MODALITY, [])
    residual_arrays: dict[str, np.ndarray] = {}
    results: dict[str, dict[str, Any]] = {}
    try:
        for benchmark in BENCHMARKS:
            frame = benchmark_frame(
                benchmark,
                shard_index=args.shard_index,
                shard_count=args.shard_count,
                max_gebco_rows=args.max_gebco_rows,
                sample_seed=args.gebco_sample_seed,
            )
            results[benchmark] = {}
            for mode in CONTEXT_MODES:
                residuals, pits = predict_residuals_and_pit(
                    predictor, frame, benchmark=benchmark, mode=mode, exclusions=exclusions,
                    batch_size=args.batch_size, context_build_batch_size=args.context_build_batch_size,
                    context_query_workers=args.context_query_workers, chunk_rows=args.chunk_rows,
                )
                residual_arrays[f"{benchmark}__{mode}__residuals"] = residuals
                residual_arrays[f"{benchmark}__{mode}__pit"] = pits
                results[benchmark][mode] = summarize(residuals, pits)
    finally:
        del predictor
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    document = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "evaluation": identity,
        "execution_shard": {"index": args.shard_index, "count": args.shard_count, "partition": "deterministic_strided_rows"},
        "paper_reference": {"doi": PAPER_DOI, "table": 4, "models": PAPER_RESULTS},
        "context_exclusions": list(exclusions),
        "results": results,
    }
    atomic_yaml(output, document)
    if args.worker:
        np.savez(output.with_suffix(".npz"), **residual_arrays)
    elif not args.no_plot:
        plot_results(document, plot_output, dpi=args.plot_dpi)
    print(f"[bath2-eval] wrote metrics {output}", flush=True)


if __name__ == "__main__":
    main()
