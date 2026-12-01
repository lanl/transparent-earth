"""Evaluate and plot the focused eight-benchmark BigBase4 comparison figure.

The figure contains three geothermal panels, three workshop-bathymetry P60
panels, and two lithology panels. Evaluation uses every query row or a
deterministic one-million-row subset, whichever is smaller, and computes only
the variants displayed in the figure.
"""

from __future__ import annotations

from other_models.heat_flow import cohort
import argparse
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/ten-matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np

from evaluations.summarize_workshop_bathymetry_p60 import load_metrics as load_bathymetry_metrics
from plotting.plot_bigbase2_benchmark_comparison import (
    Benchmark,
    SIMPLIFIED_COLORS,
    draw_panel,
    format_value,
    load_bigbase2_metrics,
)
from spatial_index_service import (
    AUTHKEY_ENV,
    READY_ENV,
    SOCKET_ENV,
    launch_configured_node_local_service,
    normalize_spatial_index_config,
)
from train import load_config


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = Path("runs/bigbase4/v02_node_local_spatial_index_2node")
DEFAULT_PROTOCOL = Path("configs/bigbase3/benchmark_protocol.yaml")
FOCUSED_BENCHMARKS = (
    "bottom_hole_temperature",
    "geothermal_gradient_colombia",
    "vertical_heat_flux",
    "force_lithology",
    "geolink_lithology",
)
PANELS = (
    Benchmark(
        "bottom_hole_temperature",
        "1) Bottom-hole Temperature",
        "Aljubran & Horne (2024)",
        "MAE (°C) ↓  (lower is better)",
        (6.4,),
        8.0,
    ),
    Benchmark(
        "geothermal_gradient_colombia",
        "2) Geothermal Gradient",
        "Mejía-Fragoso et al. (2024)",
        "MAE (°C/km) ↓  (lower is better)",
        (2.68,),
        5.0,
    ),
    Benchmark(
        "vertical_heat_flux",
        "3) Vertical Heat Flux",
        "AFQ (refit on our split)",
        "RMSE (mW/m²) ↓  (lower is better)",
        (cohort.reference_rmse(),),
        26.0,
    ),
    Benchmark(
        "gebco",
        "4) Filtered GEBCO Bathymetry",
        "Sandwell et al. (2026); ≥4 km",
        "P60 absolute error (m) ↓  (lower is better)",
        (79.0,),
        100.0,
    ),
    Benchmark(
        "seamounts",
        "5) Seamount Summits",
        "Sandwell et al. (2026)",
        "P60 absolute error (m) ↓  (lower is better)",
        (90.0,),
        220.0,
    ),
    Benchmark(
        "deeps",
        "6) Ocean Deeps",
        "Sandwell et al. (2026)",
        "P60 absolute error (m) ↓  (lower is better)",
        (208.0,),
        300.0,
    ),
    Benchmark(
        "force_lithology",
        "7) Lithology — FORCE",
        "Carvalho et al. (2026)",
        "Accuracy (%) ↑  (higher is better)",
        (72.0,),
        87.0,
    ),
    Benchmark(
        "geolink_lithology",
        "8) Lithology — GeoLink",
        "Carvalho et al. (2026)",
        "Accuracy (fraction) ↑  (higher is better)",
        (0.49,),
        0.59,
    ),
)


def resolve(path: Path) -> Path:
    path = path.expanduser()
    return path if path.is_absolute() else ROOT / path


def run(command: list[str]) -> None:
    print("[bigbase4-figure] " + " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def evaluate(args: argparse.Namespace, *, focused_benchmarks=FOCUSED_BENCHMARKS) -> None:
    run_dir = resolve(args.run_dir)
    checkpoint = resolve(args.checkpoint) if args.checkpoint else run_dir / "best.pt"
    config = resolve(args.config) if args.config else run_dir / "config.yaml"
    focused_metrics = (
        resolve(args.focused_metrics)
        if args.focused_metrics
        else run_dir / "benchmark_metrics.best.focused-eight-figure.yaml"
    )
    bathymetry_metrics = (
        resolve(args.bathymetry_metrics)
        if args.bathymetry_metrics
        else run_dir / "paper_bathymetry_metrics.best.yaml"
    )

    focused = [
        sys.executable,
        "-m",
        "evaluations.evaluate_bigbase2_benchmarks",
        "--checkpoint",
        str(checkpoint),
        "--config",
        str(config),
        "--protocol",
        str(resolve(args.protocol)),
        "--output",
        str(focused_metrics),
        "--devices",
        args.devices,
        "--batch-size",
        str(args.batch_size),
        "--context-build-batch-size",
        str(args.context_build_batch_size),
        "--context-query-workers",
        str(args.context_query_workers),
        "--profile",
        "complete",
        "--max-query-rows",
        str(args.max_query_rows),
        "--comparison-plot-only",
        "--if-needed",
        "--benchmarks",
        *focused_benchmarks,
    ]
    bathymetry = [
        sys.executable,
        "-m",
        "evaluations.evaluate_bath2_paper",
        "--run-dir",
        str(run_dir),
        "--checkpoint",
        str(checkpoint),
        "--config",
        str(config),
        "--output",
        str(bathymetry_metrics),
        "--devices",
        args.devices,
        "--batch-size",
        str(args.batch_size),
        "--context-build-batch-size",
        str(args.context_build_batch_size),
        "--context-query-workers",
        str(args.context_query_workers),
        "--max-gebco-rows",
        str(args.max_query_rows),
        "--gebco-sample-seed",
        "42",
        "--if-needed",
        "--no-plot",
    ]
    if args.force:
        focused.append("--force")
        bathymetry.append("--force")

    config_document = load_config(config)
    service = None
    service_environment = {
        key: os.environ.get(key) for key in (SOCKET_ENV, AUTHKEY_ENV, READY_ENV)
    }
    if (
        normalize_spatial_index_config(config_document["data"])["backend"]
        == "node_local_service"
        and not os.environ.get(SOCKET_ENV)
    ):
        service = launch_configured_node_local_service(
            config_document,
            config,
            local_rank=0,
        )
        assert service is not None
        settings = normalize_spatial_index_config(config_document["data"])
        status = service.wait_ready(settings["startup_timeout_seconds"])
        print(
            f"[bigbase4-figure] node-local spatial index ready "
            f"indexes={status['indexes']} pid={status['pid']}",
            flush=True,
        )
    try:
        run(focused)
        run(bathymetry)
    finally:
        if service is not None:
            service.close()
            # A subsequent evaluation must launch its own service, rather than
            # inherit the socket of the service that was just shut down.
            for key, value in service_environment.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def make_plot(
    focused_metrics_path: Path,
    bathymetry_metrics_path: Path,
    output: Path,
    *,
    with_target_output: Path,
    dpi: int,
    model_label: str,
    panels: tuple[Benchmark, ...] = PANELS,
    with_target_title: str | None = "One Model to Rule Them All",
) -> None:
    focused = load_bigbase2_metrics(focused_metrics_path)
    bathymetry_document = load_bathymetry_metrics(bathymetry_metrics_path)
    bathymetry = {
        benchmark: (
            float(modes["pretrain_no_target"]["p60_absolute_residual_m"]),
            float(modes["pretrain_with_target"]["p60_absolute_residual_m"]),
        )
        for benchmark, modes in bathymetry_document["results"].items()
    }
    values = {**focused, **bathymetry}

    def draw_with_target_panel(axis: plt.Axes, panel: Benchmark) -> None:
        displayed = (float(panel.reference_values[0]), float(values[panel.key][1]))
        panel_ylim = max(displayed) * 1.22
        for index, (value, color) in enumerate(
            zip(displayed, (SIMPLIFIED_COLORS[0], SIMPLIFIED_COLORS[2]), strict=True)
        ):
            axis.bar(index, value, width=0.68, color=color, edgecolor="none", zorder=3)
            axis.text(
                index,
                value + panel_ylim * 0.018,
                format_value(value),
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
        axis.set_ylim(0, panel_ylim)
        axis.set_xlim(-0.65, 1.65)
        axis.set_xticks([0, 1], [panel.citation, "Transparent Earth"])
        axis.tick_params(axis="x", length=0, labelsize=8.5, pad=8)
        axis.tick_params(axis="y", labelsize=8)
        axis.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.3, zorder=0)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.spines["left"].set_color("#8c8c8c")
        axis.spines["bottom"].set_color("#8c8c8c")
        axis.set_title(
            panel.metric_label,
            fontsize=10,
            fontweight="bold",
            color="#1779bd",
            pad=9,
        )
        card = FancyBboxPatch(
            (-0.015, 1.24),
            1.03,
            0.23,
            boxstyle="round,pad=0.012,rounding_size=0.04",
            transform=axis.transAxes,
            facecolor="#f4f8fc",
            edgecolor="#d3e3f1",
            linewidth=1.0,
            clip_on=False,
        )
        axis.add_patch(card)
        axis.text(
            0.5,
            1.355,
            panel.title,
            transform=axis.transAxes,
            ha="center",
            va="center",
            fontsize=11.5,
            fontweight="bold",
        )

    def save_figure(path: Path, *, with_target_only: bool) -> None:
        rows = (len(panels) + 2) // 3
        figure, axes = plt.subplots(rows, 3, figsize=(19.5, 15.5 * rows / 3), dpi=120)
        title_artist = None
        flat_axes = np.asarray(axes).ravel()
        for axis, panel in zip(flat_axes, panels, strict=False):
            if with_target_only:
                draw_with_target_panel(axis, panel)
            else:
                draw_panel(axis, panel, values[panel.key], simplified=True)
        for axis in flat_axes[len(panels):]:
            axis.axis("off")
        if with_target_only and with_target_title:
            title_artist = figure.suptitle(
                with_target_title,
                y=0.96,
                fontsize=72,
                fontweight="bold",
            )
        elif not with_target_only:
            labels = (
                "Reference benchmark",
                f"{model_label}: pretrain (no target)",
                f"{model_label}: pretrain (with target)",
            )
            colors = SIMPLIFIED_COLORS
            figure.legend(
                handles=[
                    Patch(facecolor=color, label=label)
                    for color, label in zip(colors, labels, strict=True)
                ],
                loc="lower center",
                ncol=len(labels),
                frameon=False,
                fontsize=10,
                bbox_to_anchor=(0.5, 0.012),
                columnspacing=1.7,
                handlelength=1.8,
            )
        figure.subplots_adjust(
            left=0.05,
            right=0.985,
            top=0.822 if with_target_only else 0.89,
            bottom=0.055 if with_target_only else 0.075,
            wspace=0.34,
            hspace=0.95,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(
            path,
            dpi=dpi,
            bbox_inches="tight",
            facecolor="white",
        )
        plt.close(figure)
        print(f"[bigbase4-figure] wrote {path}", flush=True)

    save_figure(output, with_target_only=False)
    save_figure(with_target_output, with_target_only=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--focused-metrics", type=Path)
    parser.add_argument("--bathymetry-metrics", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--with-target-output", type=Path)
    parser.add_argument("--devices", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--context-build-batch-size", type=int, default=1024)
    parser.add_argument("--context-query-workers", type=int, default=1)
    parser.add_argument("--max-query-rows", type=int, default=1_000_000)
    parser.add_argument("--model-label", default="BigBase4")
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.max_query_rows < 1:
        raise ValueError("--max-query-rows must be positive")
    run_dir = resolve(args.run_dir)
    focused_metrics = (
        resolve(args.focused_metrics)
        if args.focused_metrics
        else run_dir / "benchmark_metrics.best.focused-eight-figure.yaml"
    )
    bathymetry_metrics = (
        resolve(args.bathymetry_metrics)
        if args.bathymetry_metrics
        else run_dir / "paper_bathymetry_metrics.best.yaml"
    )
    output = (
        resolve(args.output)
        if args.output
        else ROOT
        / "plots/bigbase4"
        / f"{run_dir.name}_model_comparison_eight_benchmarks.png"
    )
    with_target_output = (
        resolve(args.with_target_output)
        if args.with_target_output
        else output.with_name(f"{output.stem}_with_target_only{output.suffix}")
    )
    if not args.plot_only:
        evaluate(args)
    make_plot(
        focused_metrics,
        bathymetry_metrics,
        output,
        with_target_output=with_target_output,
        dpi=args.dpi,
        model_label=args.model_label,
    )


if __name__ == "__main__":
    main()
