"""Paired local vs. global context scores on up to 10,000 test rows per modality."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parents[1]
sys.path.insert(0, str(ROOT))
from train import load_config

CACHE = ROOT / "plots/context_comparison"
RUNS = {"local": "v06_4node", "global": "v06_global_context"}
CAP = 10_000
SEED = 42


def evaluate(policy, devices):
    run = ROOT / "runs/bigbase5" / RUNS[policy]
    config = load_config(run / "config.yaml")
    if config["data"].get("always_global_context", False) != (policy == "global"):
        raise ValueError(f"Unexpected context policy for {run}")
    subprocess.run([
        sys.executable, "-u", "-m", "plotting.all_modality_scores", "--stage", "infer",
        "--run", str(run), "--output", str(CACHE / policy), "--samples", str(CAP),
        "--seed", str(SEED), "--devices", devices,
    ], cwd=ROOT, check=True)


def compare(cache):
    manifests = [json.loads((cache / policy / "manifest.json").read_text()) for policy in RUNS]
    names = manifests[0]["modalities"]
    if names != manifests[1]["modalities"] or len(set(names)) != 210 or len(names) != 210:
        raise ValueError("Expected the same 210 modalities in both evaluations")
    results = []
    for name in names:
        means = []
        cohorts = []
        for policy, manifest in zip(RUNS, manifests, strict=True):
            path = cache / policy / "cache" / name
            meta = json.loads(path.with_suffix(".json").read_text())
            if meta["signature"] != manifest["signature"] or meta["status"] != "ok":
                raise ValueError(f"Incomplete {policy} scores for {name}")
            frame = pd.read_parquet(path.with_suffix(".parquet"))
            if len(frame) != min(CAP, meta["test_pool"]) or not len(frame):
                raise ValueError(f"Unexpected {policy} sample count for {name}")
            # Includes row IDs when available; external benchmarks carry their
            # query coordinates, depth and observed value in the frame instead.
            cohorts.append(frame.drop(columns="score").reset_index(drop=True))
            metric = meta["metric"]
            scores = frame.score
            if not np.isfinite(scores).all() or (scores < 0).any():
                raise ValueError(f"Invalid {metric} for {policy}/{name}")
            means.append(float(scores.mean()))
        pd.testing.assert_frame_equal(*cohorts, check_exact=True, obj=name)
        local, worldwide = means
        accuracy = metric == "Accuracy"
        results.append(dict(modality=name, metric=metric, samples=len(frame), local=local,
                            global_score=worldwide, improvement_percent=(
                                100 * (worldwide-local) / worldwide if worldwide and not accuracy else np.nan),
                            accuracy_gain_pp=local-worldwide if accuracy else np.nan))
    return pd.DataFrame(results)


def histogram(ax, frame, title, change, higher_is_better=False):
    valid = change.dropna()
    x = valid[valid != 0]
    edges = np.arange(-50, 55, 5)
    # Equal-width interior bins; pool extreme ratios into labeled tail bins.
    heights = np.r_[(x < -50).sum(), np.histogram(x[(x >= -50) & (x < 50)], edges)[0],
                    (x >= 50).sum()]
    centers = np.arange(-52.5, 55, 5)
    ax.bar(centers, heights, width=5, color="#148574", edgecolor="white", linewidth=.7)
    ax.axvline(0, color="#263238", lw=1)
    ax.set_xticks([-52.5, -25, 0, 25, 52.5], ["<−50", "−25", "0", "25", "≥50"])
    ax.set(xlim=(-55,55), ylabel="Modalities")
    local_wins = (frame.local < frame.global_score).sum()
    global_wins = (frame.local > frame.global_score).sum()
    if higher_is_better:
        local_wins, global_wins = global_wins, local_wins
    ties = (frame.local == frame.global_score).sum()
    ax.set_title(f"{title}\nLocal better {local_wins}   Global better {global_wins}   Ties {ties}")
    if change.isna().any():
        ax.text(.02, .95, f"Zero global score (ratio undefined): {change.isna().sum()}",
                transform=ax.transAxes, va="top")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", default="0,1,2,3,4,5,6,7")
    args = parser.parse_args()
    for policy in RUNS:
        evaluate(policy, args.devices)
    scores = compare(CACHE)
    scores.to_csv(PAPER / "context_comparison.csv", index=False)
    plt.rcParams.update({"font.size": 12})
    fig, axes = plt.subplots(2, figsize=(8, 6.5), sharex=False, layout="constrained")
    categorical = scores.metric.eq("Accuracy")
    histogram(axes[0], scores[~categorical], "CRPS and circular CRPS", scores.loc[~categorical, "improvement_percent"])
    histogram(axes[1], scores[categorical], "Classification accuracy", scores.loc[categorical, "accuracy_gain_pp"], higher_is_better=True)
    axes[1].set_xlabel("Accuracy difference (percentage points)\n← Global context better     |     Local context better →")
    axes[0].set_xlabel("CRPS difference (% of global-context score)\n← Global context better     |     Local context better →")
    for ext in ("pdf", "png"):
        fig.savefig(PAPER / f"context_comparison.{ext}", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
