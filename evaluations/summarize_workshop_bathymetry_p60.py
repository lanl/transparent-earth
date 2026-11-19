"""Build a compact P60 comparison table for the workshop bathymetry benchmark."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import yaml

from evaluations.evaluate_bath2_paper import PAPER_RESULTS


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_METRICS = (
    (
        "TEN Bath2 v01",
        Path("runs/bath2/v01_swot_workshop_bathymetry/paper_bathymetry_metrics.best.yaml"),
    ),
    (
        "TEN Bath2 v02",
        Path("runs/bath2/v02_swot_workshop_bathymetry_128bins/paper_bathymetry_metrics.best.yaml"),
    ),
    (
        "TEN BigBase4 v02",
        Path(
            "runs/bigbase4/v02_node_local_spatial_index_2node/"
            "paper_bathymetry_metrics.best.yaml"
        ),
    ),
)
BENCHMARKS = ("gebco", "seamounts", "deeps")
EXPECTED_GEBCO_BASENAME = "paper1_gebco_test_ge4km.parquet"
MODES = (
    ("pretrain_no_target", "without target context"),
    ("pretrain_with_target", "with target context"),
)


def resolve(path: Path) -> Path:
    path = path.expanduser()
    return path if path.is_absolute() else ROOT / path


def load_metrics(path: Path) -> dict[str, Any]:
    resolved = resolve(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"benchmark metrics do not exist: {resolved}")
    payload = yaml.safe_load(resolved.read_text())
    if not isinstance(payload, dict) or not isinstance(payload.get("results"), dict):
        raise ValueError(f"invalid benchmark metrics: {resolved}")
    benchmark = payload.get("evaluation", {}).get("benchmarks", {}).get("gebco", {})
    if Path(str(benchmark.get("path", ""))).name != EXPECTED_GEBCO_BASENAME:
        raise ValueError(
            f"{resolved}: GEBCO metrics predate the >=4 km benchmark; rerun evaluation"
        )
    sampling = payload.get("evaluation", {}).get("gebco_sampling", {})
    expected_rows = int(sampling.get("evaluated_rows", 5_466_518))
    for mode, _label in MODES:
        count = payload["results"].get("gebco", {}).get(mode, {}).get("count")
        if count != expected_rows:
            raise ValueError(
                f"{resolved}: {mode} GEBCO rows={count}; expected={expected_rows}"
            )
    return payload


def format_value(value: float | None) -> str:
    return "—" if value is None else f"{value:.1f}"


def comparison_rows(metrics: tuple[tuple[str, Path], ...]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model, results in PAPER_RESULTS.items():
        rows.append(
            {
                "model": model,
                "context": "paper protocol",
                **{benchmark: results[benchmark][2] for benchmark in BENCHMARKS},
            }
        )
    for model, path in metrics:
        results = load_metrics(path)["results"]
        for mode, context_label in MODES:
            rows.append(
                {
                    "model": model,
                    "context": context_label,
                    **{
                        benchmark: float(results[benchmark][mode]["p60_absolute_residual_m"])
                        for benchmark in BENCHMARKS
                    },
                }
            )
    return rows


def markdown_table(rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Workshop bathymetry P60 comparison",
        "",
        "| Model | Context protocol | GEBCO P60 (m) | Seamount P60 (m) | Deeps P60 (m) |",
        "|---|---|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['context']} | "
            f"{format_value(row['gebco'])} | {format_value(row['seamounts'])} | "
            f"{format_value(row['deeps'])} |"
        )
    lines.extend(
        [
            "",
            "P60 is the 60th percentile of absolute depth residuals; lower is better. "
            "GEBCO includes only rows at least 4 km from every workshop training sounding. "
            "Target-context evaluations use workshop training/validation soundings only; "
            "benchmark query rows are never supplied as context. Paper values are from "
            "Table 4 of Sandwell et al. (2026); the two older V32 models did not report "
            "seamount P60.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bigbase4-metrics",
        type=Path,
        default=DEFAULT_METRICS[2][1],
        help="BigBase4 benchmark metrics YAML",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "runs/bigbase4/v02_node_local_spatial_index_2node/"
            "paper_bathymetry_p60_comparison.best.md"
        ),
        help="Markdown output path",
    )
    parser.add_argument("--csv-output", type=Path, help="Optional CSV output path")
    parser.add_argument(
        "--exclude-bath2",
        action="store_true",
        help="Compare the paper models only with BigBase4 (omit legacy Bath2 runs)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = (("TEN BigBase4 v02", args.bigbase4_metrics),)
    if not args.exclude_bath2:
        metrics = DEFAULT_METRICS[:2] + metrics
    rows = comparison_rows(metrics)

    output = resolve(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(markdown_table(rows))
    print(f"[p60-table] wrote {output}")

    if args.csv_output is not None:
        csv_output = resolve(args.csv_output)
        csv_output.parent.mkdir(parents=True, exist_ok=True)
        with csv_output.open("w", newline="") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=("model", "context", "gebco", "seamounts", "deeps")
            )
            writer.writeheader()
            writer.writerows(rows)
        print(f"[p60-table] wrote {csv_output}")


if __name__ == "__main__":
    main()
