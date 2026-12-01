"""Plot Sandro's reference benchmark results beside BigBase2 results.

The hard-coded reference values are transcribed from
``model_comparison_75M_clean.png``.  BigBase2 values are read from a small
YAML/JSON file so the figure can be regenerated as checkpoints mature.

Example (evaluate the newest ``best.pt`` if needed, then plot):
    uv run python -m plotting.plot_bigbase2_benchmark_comparison \
        --exclude-swot

The default evaluation profile uses every usable test row, capped at one
million queries per benchmark.  ``--figure`` restores the legacy small
comparison subsets.  The plotted geothermal-gradient and GeoLink values retain
their paper-specific comparison variants in every profile.
"""

from __future__ import annotations

from other_models.heat_flow import cohort
import argparse
from dataclasses import dataclass, replace
from pathlib import Path
import subprocess
import sys
import textwrap
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np
import yaml


DEFAULT_PROFILE = "complete"


@dataclass(frozen=True)
class Benchmark:
    key: str
    title: str
    citation: str
    metric_label: str
    reference_values: tuple[float | None, ...]
    ylim: float


REFERENCE_SERIES = (
    "Reference benchmark",
    "Reference model: pretrain (no target)",
    "Reference model: pretrain (with target)",
    "Reference model: fine-tune (no target)",
    "Reference model: fine-tune (target)",
    "Reference model: single target (no target)",
    "Reference model: single target (with target)",
)

BIGBASE2_SERIES = (
    "BigBase2: pretrain (no target)",
    "BigBase2: pretrain (with target)",
    "BigBase2: fine-tune (no target) — TBD",
    "BigBase2: fine-tune (target) — TBD",
    "BigBase2: single target (no target) — TBD",
    "BigBase2: single target (with target) — TBD",
)

SIMPLIFIED_SERIES_LABELS = (
    REFERENCE_SERIES[0],
    BIGBASE2_SERIES[0],
    BIGBASE2_SERIES[1],
)

SERIES_LABELS = (
    REFERENCE_SERIES[0],
    REFERENCE_SERIES[1],
    BIGBASE2_SERIES[0],
    REFERENCE_SERIES[2],
    BIGBASE2_SERIES[1],
    REFERENCE_SERIES[3],
    BIGBASE2_SERIES[2],
    REFERENCE_SERIES[4],
    BIGBASE2_SERIES[3],
    REFERENCE_SERIES[5],
    BIGBASE2_SERIES[4],
    REFERENCE_SERIES[6],
    BIGBASE2_SERIES[5],
)

COLORS = (
    "#b3b3b3",
    "#91c4e4",
    "#7fcdbb",
    "#5d9fd0",
    "#168a72",
    "#2b88ba",
    "#7fcdbb",
    "#0f6fa5",
    "#168a72",
    "#f1ad7b",
    "#7fcdbb",
    "#ed7628",
    "#168a72",
)

SIMPLIFIED_COLORS = (
    COLORS[0],
    COLORS[2],
    COLORS[4],
)

BAR_WIDTH = 0.68
# Each BigBase2 bar directly touches its comparable reference bar. Larger gaps
# separate the no-target/target pairs and the pretrain/fine-tune regimes.
X_POSITIONS = np.asarray(
    [
        0.0,
        1.15,
        1.83,
        2.98,
        3.66,
        4.81,
        5.49,
        6.64,
        7.32,
        8.47,
        9.15,
        10.30,
        10.98,
    ]
)
BIGBASE2_DISPLAY_INDICES = frozenset({2, 4, 6, 8, 10, 12})

BENCHMARKS = (
    Benchmark(
        "bottom_hole_temperature",
        "1) Bottom-hole Temperature",
        "Aljubran & Horne (2024)",
        "MAE (°C) ↓  (lower is better)",
        (6.4, 9.1, 9.1, 7.8, 6.4, 6.1, 5.1),
        11.1,
    ),
    Benchmark(
        "geothermal_gradient_colombia",
        "2) Geothermal Gradient",
        "Mejía-Fragoso et al. (2024)",
        # The paper's 2.68 test result is MAE (its reported RMSE is 3.58).
        "MAE (°C/km) ↓  (lower is better)",
        (2.68, 6.02, 4.47, 4.3, 3.3, 2.6, 2.6),
        7.3,
    ),
    Benchmark(
        "vertical_heat_flux",
        "3) Vertical Heat Flux",
        "AFQ (refit on our split)",
        "RMSE (mW/m²) ↓  (lower is better)",
        (cohort.reference_rmse(), None, None, None, None, None, None),
        66.5,
    ),
    Benchmark(
        "global_bathymetry",
        "4) Global Bathymetry — 2024",
        "Harper & Sandwell (2024)",
        "RMSE (m) ↓  (lower is better)",
        (109.0, 183.0, 182.0, 130.0, 47.9, 121.0, 47.9),
        222.0,
    ),
    Benchmark(
        "swot_bathymetry",
        "5) SWOT Bathymetry — 2025",
        "Salajegheh et al. (2025)",
        "MAE (m) ↓  (lower is better)",
        (62.0, 183.0, 156.0, 150.0, 119.0, 120.0, 52.1),
        222.0,
    ),
    Benchmark(
        "force_lithology",
        "6) Lithology — FORCE",
        "Carvalho et al. (2026)",
        "Accuracy (%) ↑  (higher is better)",
        (72.0, None, None, None, None, 73.0, None),
        87.0,
    ),
    Benchmark(
        "geolink_lithology",
        "7) Lithology — GeoLink",
        "Carvalho et al. (2026)",
        "Accuracy (fraction) ↑  (higher is better)",
        (0.49, None, None, None, None, 0.51, None),
        0.59,
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metrics",
        type=Path,
        default=None,
        help="Metrics cache. Defaults to the selected run's profile cache.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("runs/bigbase2/v01_sandro_benchmarks/best.pt"),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("runs/bigbase2/v01_sandro_benchmarks/config.yaml"),
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("configs/bigbase2/benchmark_protocol.yaml"),
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Evaluation device; CPU avoids contention with live GPU training.",
    )
    parser.add_argument(
        "--eval-devices",
        default="0,1,2,3,4,5,6,7",
        help=(
            "Comma-separated CUDA devices for sharded evaluation "
            "(default: all eight GPUs). Pass an empty string to disable."
        ),
    )
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=256,
        help="Evaluation batch size per GPU (default: 256).",
    )
    parser.add_argument(
        "--eval-context-build-batch-size",
        type=int,
        default=1024,
        help="CPU context-construction chunk size (default: 1024).",
    )
    parser.add_argument(
        "--eval-context-query-workers",
        type=int,
        default=8,
        help="CPU workers per GPU shard for nearest-neighbor context queries (default: 8).",
    )
    parser.add_argument(
        "--no-eval-context-prefetch",
        action="store_true",
        help="Disable asynchronous evaluation context prefetching.",
    )
    profile = parser.add_mutually_exclusive_group()
    profile.add_argument(
        "--quick",
        action="store_true",
        help="Use reduced, explicitly labeled early-preview query subsets.",
    )
    profile.add_argument(
        "--complete",
        action="store_true",
        help=(
            "Explicitly select the default complete profile: evaluate every "
            "usable test row up to the query cap."
        ),
    )
    profile.add_argument(
        "--figure",
        action="store_true",
        help="Use the legacy smaller comparison subsets.",
    )
    parser.add_argument("--quick-rows", type=int, default=128)
    query_cap = parser.add_mutually_exclusive_group()
    query_cap.add_argument(
        "--eval-max-query-rows",
        type=int,
        default=1_000_000,
        help="Maximum evaluation queries per benchmark (default: 1000000).",
    )
    query_cap.add_argument(
        "--all-query-rows",
        action="store_true",
        help="Evaluate every usable benchmark test row without a cap.",
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Do not evaluate; require an existing metrics cache.",
    )
    parser.add_argument(
        "--force-evaluate",
        action="store_true",
        help="Recompute even when checkpoint/config/protocol fingerprints match.",
    )
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument(
        "--exclude-swot",
        action="store_true",
        help="Omit SWOT, which is not part of the current BigBase2 effort.",
    )
    parser.add_argument(
        "--simplified",
        action="store_true",
        help=(
            "Show only the reference benchmark and BigBase2 pretrain bars; "
            "omit all reference-model results. SWOT remains omitted unless "
            "--include-swot-in-simplified is supplied."
        ),
    )
    parser.add_argument(
        "--include-swot-in-simplified",
        action="store_true",
        help="Include the seventh SWOT/raw-bathymetry panel in simplified mode.",
    )
    parser.add_argument(
        "--model-label",
        default="BigBase2",
        help="Model-family label used in the legend and methodological note.",
    )
    parser.add_argument(
        "--no-note",
        action="store_true",
        help="Omit the methodological footer below the panels.",
    )
    parser.add_argument(
        "--title",
        default=None,
        help="Optional overall figure title.",
    )
    return parser.parse_args()


def load_bigbase2_metrics(path: Path) -> dict[str, tuple[float | None, float | None]]:
    if not path.exists():
        raise FileNotFoundError(f"metrics file does not exist: {path}")
    with path.open("r", encoding="utf-8") as stream:
        document = yaml.safe_load(stream)
    if not isinstance(document, dict):
        raise ValueError("metrics file must contain a mapping")
    raw_benchmarks = document.get("benchmarks", document)
    if not isinstance(raw_benchmarks, dict):
        raise ValueError("metrics 'benchmarks' must be a mapping")

    results: dict[str, tuple[float | None, float | None]] = {}
    valid_keys = {benchmark.key for benchmark in BENCHMARKS}
    unknown = sorted(set(raw_benchmarks) - valid_keys)
    if unknown:
        raise ValueError(f"unknown benchmark metric keys: {unknown}")
    raw_variants = document.get("benchmark_variants", {})
    if not isinstance(raw_variants, dict):
        raise ValueError("metrics 'benchmark_variants' must be a mapping")

    for benchmark in BENCHMARKS:
        entry = raw_benchmarks.get(benchmark.key, {})
        if benchmark.key == "geothermal_gradient_colombia":
            gradient_variants = raw_variants.get(benchmark.key, {})
            if not isinstance(gradient_variants, dict):
                raise ValueError("geothermal gradient variants must be a mapping")
            entry = gradient_variants.get(
                "paper_range_seed42_80_20_context",
                gradient_variants.get("colombia_gradient_context", entry),
            )
        elif benchmark.key == "geolink_lithology":
            geolink_variants = raw_variants.get(benchmark.key, {})
            if not isinstance(geolink_variants, dict):
                raise ValueError("GeoLink variants must be a mapping")
            entry = geolink_variants.get(
                "paper_complete_sequence50_interval50", entry
            )
        if entry is None:
            entry = {}
        if not isinstance(entry, dict):
            raise ValueError(f"metric entry {benchmark.key!r} must be a mapping")
        no_target = _optional_metric(entry.get("pretrain_no_target"), benchmark.key)
        with_target = _optional_metric(
            entry.get("pretrain_with_target"), benchmark.key
        )
        results[benchmark.key] = (no_target, with_target)
    return results


def load_metrics_document(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        document = yaml.safe_load(stream)
    if not isinstance(document, dict):
        raise ValueError("metrics file must contain a mapping")
    return document


def _optional_metric(value: Any, benchmark_key: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"metrics for {benchmark_key!r} must be numbers or null")
    result = float(value)
    if not np.isfinite(result) or result < 0:
        raise ValueError(f"metrics for {benchmark_key!r} must be finite and nonnegative")
    return result


def format_value(value: float) -> str:
    if np.isclose(value, round(value)):
        return str(int(round(value)))
    if np.isclose(value * 10.0, round(value * 10.0)):
        return f"{value:.1f}"
    return f"{value:.2f}"


def selected_profile(args: argparse.Namespace) -> str:
    if args.quick:
        return "quick"
    if args.figure:
        return "figure"
    return DEFAULT_PROFILE


def draw_panel(
    ax: plt.Axes,
    benchmark: Benchmark,
    bigbase2_values: tuple[float | None, float | None],
    *,
    simplified: bool = False,
) -> None:
    if simplified:
        values = (
            benchmark.reference_values[0],
            bigbase2_values[0],
            bigbase2_values[1],
        )
        colors = SIMPLIFIED_COLORS
        x = np.arange(len(values), dtype=float)
        bigbase2_display_indices = frozenset({1, 2})
    else:
        values = (
            benchmark.reference_values[0],
            benchmark.reference_values[1],
            bigbase2_values[0],
            benchmark.reference_values[2],
            bigbase2_values[1],
            benchmark.reference_values[3],
            None,
            benchmark.reference_values[4],
            None,
            benchmark.reference_values[5],
            None,
            benchmark.reference_values[6],
            None,
        )
        colors = COLORS
        x = X_POSITIONS
        bigbase2_display_indices = BIGBASE2_DISPLAY_INDICES
    numeric_values = [float(value) for value in values if value is not None]
    displayed_max = max(numeric_values, default=0.0)
    panel_ylim = (
        displayed_max * 1.22
        if simplified
        else max(benchmark.ylim, displayed_max * 1.16)
    )
    placeholder_height = panel_ylim * 0.055

    for index, (value, color) in enumerate(zip(values, colors, strict=True)):
        if value is None:
            is_bigbase2 = index in bigbase2_display_indices
            ax.bar(
                x[index],
                placeholder_height,
                width=BAR_WIDTH,
                facecolor=color if is_bigbase2 else "#f7f7f7",
                edgecolor=color if is_bigbase2 else "#9d9d9d",
                alpha=0.38 if is_bigbase2 else 1.0,
                hatch="////",
                linewidth=0.8,
                zorder=3,
            )
            ax.text(
                x[index],
                placeholder_height + panel_ylim * 0.018,
                "TBD",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
            continue
        ax.bar(
            x[index],
            value,
            width=BAR_WIDTH,
            color=color,
            edgecolor="none",
            zorder=3,
        )
        ax.text(
            x[index],
            value + panel_ylim * 0.018,
            format_value(value),
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    if not simplified:
        # Separate the directly comparable pretrain pairs from later regimes.
        for boundary in (4.235, 7.895):
            ax.axvline(
                boundary,
                color="#b8c1ca",
                linewidth=0.9,
                linestyle=":",
                zorder=1,
            )
    ax.set_ylim(0, panel_ylim)
    ax.set_xlim(-0.65, x[-1] + 0.65)
    ax.set_xticks([])
    ax.tick_params(axis="x", length=0)
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.3, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#8c8c8c")
    ax.spines["bottom"].set_color("#8c8c8c")
    ax.set_title(
        benchmark.metric_label,
        fontsize=10,
        fontweight="bold",
        color="#1779bd",
        pad=9,
    )

    card = FancyBboxPatch(
        (-0.015, 1.19),
        1.03,
        0.31,
        boxstyle="round,pad=0.012,rounding_size=0.04",
        transform=ax.transAxes,
        facecolor="#f4f8fc",
        edgecolor="#d3e3f1",
        linewidth=1.0,
        clip_on=False,
    )
    ax.add_patch(card)
    ax.text(
        0.5,
        1.405,
        benchmark.title,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.text(
        0.5,
        1.29,
        benchmark.citation,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=9,
        color="#505050",
    )


def make_figure(
    bigbase2_metrics: dict[str, tuple[float | None, float | None]],
    *,
    include_swot: bool,
    title: str | None,
    evaluation_note: str | None = None,
    simplified: bool = False,
    show_note: bool = True,
    model_label: str = "BigBase2",
) -> plt.Figure:
    benchmarks = [
        benchmark
        for benchmark in BENCHMARKS
        if include_swot or benchmark.key != "swot_bathymetry"
    ]
    if simplified:
        benchmarks = [
            replace(
                benchmark,
                title=f"{index}) {benchmark.title.split(') ', 1)[-1]}",
            )
            for index, benchmark in enumerate(benchmarks, start=1)
        ]
        columns = 4 if len(benchmarks) > 6 else 3
        figure, axes = plt.subplots(
            2,
            columns,
            figsize=(6.5 * columns, 10.5),
            dpi=120,
        )
    else:
        figure, axes = plt.subplots(2, 4, figsize=(26, 10.5), dpi=120)
    flat_axes = np.asarray(axes).ravel()
    for ax, benchmark in zip(flat_axes, benchmarks, strict=False):
        draw_panel(
            ax,
            benchmark,
            bigbase2_metrics[benchmark.key],
            simplified=simplified,
        )
    for ax in flat_axes[len(benchmarks) :]:
        ax.axis("off")

    legend_colors = SIMPLIFIED_COLORS if simplified else COLORS
    legend_labels = SIMPLIFIED_SERIES_LABELS if simplified else SERIES_LABELS
    if model_label != "BigBase2":
        legend_labels = tuple(
            label.replace("BigBase2", model_label) for label in legend_labels
        )
    handles = [
        Patch(facecolor=color, label=label)
        for color, label in zip(legend_colors, legend_labels, strict=True)
    ]
    figure.legend(
        handles=handles,
        loc="lower center",
        ncol=3 if simplified else 7,
        frameon=False,
        fontsize=9,
        bbox_to_anchor=(0.5, 0.012),
        columnspacing=1.5,
        handlelength=1.7,
    )
    note = (
        f"{model_label} uses the same test rows and metric/subset for both bars. "
        "Continuous point estimates use the original V01 decoder: PMF "
        "expectation in model-target space, followed by the inverse transform. "
        "Bathymetry excludes elevation context because that source contains "
        "seafloor topography; elevation remains available to every other task. "
        "Geothermal-gradient bars use truthful Colombia-specific query text, no "
        "Colombia BHT, and the configured target limit for Colombia gradient context in the with-target "
        "case. GeoLink uses all benchmark-test rows and source-defined "
        "context from every permitted Sandro training/predictor row (6 per log; "
        f"plus 20 training lithologies with target); other {model_label} bars use "
        "train/validation context only."
    )
    if evaluation_note:
        note = f"{evaluation_note}  {note}"
    wrapped_note = textwrap.fill(
        note,
        width=220,
        break_long_words=False,
        break_on_hyphens=False,
    )
    if show_note:
        figure.text(
            0.5,
            0.105,
            wrapped_note,
            ha="center",
            va="center",
            fontsize=8.5,
            color="#505860",
        )
    if title:
        figure.suptitle(title, y=0.995, fontsize=15, fontweight="bold")
    figure.subplots_adjust(
        left=0.045,
        right=0.99,
        top=0.79,
        bottom=0.17 if show_note else 0.11,
        wspace=0.34,
        hspace=0.92,
    )
    return figure


def main() -> None:
    args = parse_args()
    profile = selected_profile(args)
    run_dir = args.checkpoint.expanduser().resolve().parent
    profile_suffix = (
        f"{profile}-all" if args.all_query_rows else profile
    )
    metrics_path = args.metrics or run_dir / f"benchmark_metrics.{profile_suffix}.yaml"
    output_path = args.output or Path(
        f"plots/bigbase2/model_comparison_{profile_suffix}.png"
    )
    if not args.plot_only:
        command = [
            sys.executable,
            "-m",
            "evaluations.evaluate_bigbase2_benchmarks",
            "--checkpoint",
            str(args.checkpoint),
            "--config",
            str(args.config),
            "--protocol",
            str(args.protocol),
            "--output",
            str(metrics_path),
            "--device",
            args.device,
            "--batch-size",
            str(args.eval_batch_size),
            "--context-build-batch-size",
            str(args.eval_context_build_batch_size),
            "--context-query-workers",
            str(args.eval_context_query_workers),
            "--profile",
            profile,
            "--quick-rows",
            str(args.quick_rows),
            "--if-needed",
            "--comparison-plot-only",
        ]
        if args.no_eval_context_prefetch:
            command.append("--no-context-prefetch")
        if args.all_query_rows:
            command.append("--all-query-rows")
        else:
            command.extend(
                ["--max-query-rows", str(args.eval_max_query_rows)]
            )
        if args.force_evaluate:
            command.append("--force")
        if args.eval_devices:
            command.extend(["--devices", args.eval_devices])
        subprocess.run(command, check=True)
    metrics = load_bigbase2_metrics(metrics_path)
    document = load_metrics_document(metrics_path)
    recorded_profile = document.get("benchmark_profile")
    evaluation_note = None
    title = args.title
    if recorded_profile == "quick":
        evaluation_note = "EARLY PREVIEW: reduced deterministic query subsets; not final figure metrics."
        if title is None:
            title = f"{args.model_label} early-training benchmark preview"
    recorded_cap = document.get("max_query_rows")
    if recorded_cap is not None:
        cap_note = (
            f"Evaluation uses at most {int(recorded_cap):,} deterministic test "
            "queries per benchmark."
        )
        evaluation_note = (
            cap_note
            if evaluation_note is None
            else f"{evaluation_note}  {cap_note}"
        )
    figure = make_figure(
        metrics,
        include_swot=(
            not args.exclude_swot
            and (not args.simplified or args.include_swot_in_simplified)
        ),
        title=title,
        evaluation_note=evaluation_note,
        simplified=args.simplified,
        show_note=not args.no_note,
        model_label=args.model_label,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=args.dpi, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(f"wrote {output_path}")


if __name__ == "__main__":
    main()
