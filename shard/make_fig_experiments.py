"""Create the frozen experiment figures and a machine-readable summary.

Inputs are the completed CSV artifacts from Experiments 31 and 32.  The script
does not modify the manuscript and performs no model fitting or re-analysis.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("SOURCE_DATE_EPOCH", "0")

import matplotlib as mpl

mpl.use("Agg")
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.0,
        "axes.titlesize": 9.0,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "legend.fontsize": 7.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.7,
    }
)
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_EXP31 = ROOT / "results" / "exp31_design_ablation"
DEFAULT_EXP32 = ROOT / "results" / "exp32_noninferiority"
DEFAULT_FIG_DIR = ROOT / "paper" / "figs"
DEFAULT_SUMMARY = ROOT / "results" / "exp31_exp32_summary.json"

PREFIXES = ("pca", "task_ordered", "random")
PREFIX_LABELS = ("PCA", "Task-ordered", "Random")
PARTITIONS = ("kmeans", "balanced_kmeans", "random_balanced")
PARTITION_LABELS = ("k-means", "Balanced\nk-means", "Random\nbalanced")
CELLS = (16, 64, 256)
MARGINS = {"ndcg10": 0.01, "recall100": 0.02}
TOLERANCE = 1e-12


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"empty CSV: {path}")
    return rows


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def as_bool(value: str) -> bool:
    if value == "True":
        return True
    if value == "False":
        return False
    raise ValueError(f"not a CSV boolean: {value!r}")


def one(
    rows: list[dict[str, str]], **conditions: str | int
) -> dict[str, str]:
    selected = [
        row
        for row in rows
        if all(str(row[key]) == str(value) for key, value in conditions.items())
    ]
    if len(selected) != 1:
        raise ValueError(f"expected one row for {conditions}, found {len(selected)}")
    return selected[0]


def save_pdf(fig: mpl.figure.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        path,
        format="pdf",
        bbox_inches="tight",
        pad_inches=0.025,
        metadata={
            "Title": path.stem,
            "Author": "Sergei Kurilenko",
            "Creator": "make_fig_experiments.py",
            "CreationDate": None,
            "ModDate": None,
        },
    )
    plt.close(fig)


def design_figure(
    alignment: list[dict[str, str]], output: Path
) -> dict[str, Any]:
    matrices: dict[int, np.ndarray] = {}
    records: list[dict[str, Any]] = []
    for cells in CELLS:
        matrix = np.empty((len(PREFIXES), len(PARTITIONS)), dtype=np.float64)
        for i, prefix in enumerate(PREFIXES):
            for j, partition in enumerate(PARTITIONS):
                row = one(
                    alignment,
                    encoder="e5-small",
                    prefix_design=prefix,
                    d_pub=96,
                    cells=cells,
                    partition_rule=partition,
                    global_anchor_budget=512,
                )
                value = float(row["residual_gallery_r1"])
                if not math.isfinite(value):
                    raise ValueError("non-finite R@1")
                matrix[i, j] = value
                records.append(
                    {
                        "cells": cells,
                        "prefix_design": prefix,
                        "partition_rule": partition,
                        "residual_gallery_r1": value,
                        "target_cosine_mean": float(row["target_cosine_mean"]),
                        "target_cell_anchor_coverage": float(
                            row["target_cell_anchor_coverage"]
                        ),
                        "mean_identified_span_rank": float(
                            row["mean_identified_span_rank"]
                        ),
                    }
                )
        matrices[cells] = matrix

    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.58), sharey=True)
    cmap = mpl.colormaps["viridis"]
    norm = mpl.colors.Normalize(vmin=0.0, vmax=1.0)
    meshes = []
    for panel, (ax, cells) in enumerate(zip(axes, CELLS)):
        matrix = matrices[cells]
        mesh = ax.pcolormesh(
            np.arange(4),
            np.arange(4),
            matrix,
            cmap=cmap,
            norm=norm,
            shading="flat",
            edgecolors="white",
            linewidth=1.1,
        )
        meshes.append(mesh)
        ax.set_xlim(0, 3)
        ax.set_ylim(3, 0)
        ax.set_xticks(np.arange(3) + 0.5, PARTITION_LABELS)
        ax.set_yticks(np.arange(3) + 0.5, PREFIX_LABELS)
        ax.tick_params(length=0, pad=2)
        ax.set_title(f"C = {cells}", pad=4, weight="semibold")
        ax.set_xlabel("Partition rule", labelpad=3)
        if panel == 0:
            ax.set_ylabel("Public-prefix design", labelpad=4)
        for i in range(3):
            for j in range(3):
                value = matrix[i, j]
                color = "white" if value < 0.46 else "black"
                ax.text(
                    j + 0.5,
                    i + 0.5,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8.2,
                    fontweight="semibold",
                    color=color,
                )
        for spine in ax.spines.values():
            spine.set_visible(False)

    colorbar = fig.colorbar(
        meshes[-1],
        ax=axes,
        fraction=0.027,
        pad=0.018,
        ticks=np.linspace(0, 1, 6),
    )
    colorbar.set_label("Residual-gallery R@1", labelpad=4)
    fig.suptitle(
        "Minimum-norm OLS alignment across prefix and partition designs",
        fontsize=9.5,
        fontweight="semibold",
        y=1.03,
    )
    fig.text(
        0.5,
        -0.025,
        "Frozen setting: d_pub = 96, global known-pair budget m = 512, "
        "64 targets, gallery size = 1000.",
        ha="center",
        va="top",
        fontsize=7.2,
        color="#333333",
    )
    save_pdf(fig, output)
    return {"selection": {"d_pub": 96, "known_pair_budget": 512}, "rows": records}


def case_label(row: dict[str, str]) -> str:
    encoder = {
        "multilingual-e5-small": "E5-small",
        "multilingual-e5-base": "E5-base",
    }.get(row["encoder"], row["encoder"])
    dataset = {
        "scifact": "SciFact",
        "nfcorpus": "NFCorpus",
        "arguana": "ArguAna",
        "sw": "MIRACL-sw",
        "bn": "MIRACL-bn",
    }.get(row["dataset"], row["dataset"])
    return f"{encoder} / {dataset}"


def noninferiority_figure(
    hypotheses: list[dict[str, str]], output: Path
) -> list[dict[str, Any]]:
    selected = [row for row in hypotheses if int(row["candidate_count"]) == 200]
    if len(selected) != 20:
        raise ValueError(f"expected 20 K=200 hypothesis rows, found {len(selected)}")

    first_metric = [row for row in selected if row["metric"] == "ndcg10"]
    labels = [case_label(row) for row in first_metric]
    if len(labels) != 10 or len(set(labels)) != 10:
        raise ValueError("expected ten unique K=200 cases")

    blue = "#0072B2"
    orange = "#D55E00"
    fig, axes = plt.subplots(1, 2, figsize=(7.35, 4.55), sharey=True)
    output_rows: list[dict[str, Any]] = []
    for ax, metric, title in zip(
        axes, ("ndcg10", "recall100"), ("nDCG@10", "Recall@100")
    ):
        metric_rows = {
            case_label(row): row for row in selected if row["metric"] == metric
        }
        if set(metric_rows) != set(labels):
            raise ValueError(f"case mismatch for {metric}")
        means = np.asarray(
            [float(metric_rows[label]["mean_difference"]) for label in labels]
        )
        lower = np.asarray(
            [float(metric_rows[label]["one_sided_ci95_low"]) for label in labels]
        )
        passed = np.asarray(
            [
                as_bool(metric_rows[label]["noninferior_holm_fwer"])
                for label in labels
            ]
        )
        if not np.isfinite(means).all() or not np.isfinite(lower).all():
            raise ValueError(f"non-finite forest values for {metric}")

        y = np.arange(len(labels))
        for index in range(len(labels)):
            if index % 2:
                ax.axhspan(index - 0.5, index + 0.5, color="#F4F4F4", zorder=0)
        ax.hlines(y, lower, means, color="#6B6B6B", linewidth=1.25, zorder=2)
        ax.plot(lower, y, "|", color="#6B6B6B", markersize=6, zorder=3)
        ax.scatter(
            means[passed],
            y[passed],
            s=27,
            marker="o",
            facecolor=blue,
            edgecolor="white",
            linewidth=0.45,
            zorder=4,
        )
        ax.scatter(
            means[~passed],
            y[~passed],
            s=30,
            marker="x",
            color=orange,
            linewidth=1.4,
            zorder=4,
        )
        margin = MARGINS[metric]
        ax.axvline(0.0, color="#333333", linewidth=0.8, zorder=1)
        ax.axvline(
            -margin,
            color=orange,
            linestyle=(0, (3, 2)),
            linewidth=1.0,
            zorder=1,
        )
        xmin = min(float(lower.min()), -margin) - 0.004
        xmax = max(0.004, float(means.max()) + 0.004)
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.set_yticks(y, labels)
        ax.set_title(
            f"{title} (boundary = -{margin:.2f})",
            pad=5,
            weight="semibold",
        )
        ax.set_xlabel("Paired mean difference (SHARD - raw)")
        ax.grid(axis="x", color="#D9D9D9", linewidth=0.55, zorder=0)
        ax.tick_params(axis="y", length=0)
        for label in labels:
            row = metric_rows[label]
            output_rows.append(
                {
                    "case": label,
                    "suite": row["suite"],
                    "encoder": row["encoder"],
                    "dataset": row["dataset"],
                    "metric": metric,
                    "candidate_count": 200,
                    "raw_mean": float(row["raw_mean"]),
                    "shard_mean": float(row["shard_mean"]),
                    "mean_difference": float(row["mean_difference"]),
                    "margin": float(row["margin"]),
                    "one_sided_ci95_low": float(row["one_sided_ci95_low"]),
                    "bootstrap_p_value": float(row["bootstrap_p_value"]),
                    "holm_adjusted_p": float(row["holm_adjusted_p"]),
                    "noninferior_holm_fwer": as_bool(
                        row["noninferior_holm_fwer"]
                    ),
                }
            )

    legend = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=blue,
            markeredgecolor="white",
            markersize=6,
            label="Holm pass",
        ),
        Line2D(
            [0],
            [0],
            marker="x",
            color=orange,
            linestyle="none",
            markersize=6,
            markeredgewidth=1.3,
            label="Holm fail",
        ),
        Line2D(
            [0],
            [0],
            color="#6B6B6B",
            linewidth=1.2,
            marker="|",
            markersize=6,
            label="One-sided 95% lower bound to mean",
        ),
    ]
    fig.legend(
        handles=legend,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.967),
        ncol=3,
        frameon=False,
        columnspacing=1.3,
        handletextpad=0.5,
    )
    fig.suptitle(
        "K = 200 paired non-inferiority audit",
        fontsize=9.6,
        fontweight="semibold",
        y=1.015,
    )
    fig.text(
        0.5,
        -0.02,
        "Markers encode the Holm decision over the 40 frozen case x K x metric "
        "hypotheses; horizontal segments are descriptive.",
        ha="center",
        va="top",
        fontsize=7.0,
        color="#333333",
    )
    fig.subplots_adjust(top=0.86, bottom=0.12, wspace=0.12)
    save_pdf(fig, output)
    return output_rows


def inclusive_pass(delta: float, margin: float) -> bool:
    return bool(delta >= -margin - TOLERANCE)


def summarize(
    utility: list[dict[str, str]],
    partitions: list[dict[str, str]],
    hypotheses: list[dict[str, str]],
    design_values: dict[str, Any],
    forest_values: list[dict[str, Any]],
    sources: dict[str, Path],
    figure_paths: dict[str, Path],
) -> dict[str, Any]:
    utility_rows: list[dict[str, Any]] = []
    subset_metric_passes = 0
    for prefix in PREFIXES:
        row = one(
            utility,
            encoder="e5-small",
            prefix_design=prefix,
            d_pub=96,
            candidate_count=200,
        )
        record: dict[str, Any] = {
            "prefix_design": prefix,
            "d_pub": 96,
            "candidate_count": 200,
            "top10_agreement": float(row["top10_agreement"]),
            "public_nn_overlap10_mean": float(row["public_nn_overlap10_mean"]),
        }
        for metric in ("ndcg10", "recall100"):
            raw = float(row[f"raw_{metric}"])
            shard = float(row[f"shard_{metric}"])
            delta = shard - raw
            passed = inclusive_pass(delta, MARGINS[metric])
            subset_metric_passes += int(passed)
            record[metric] = {
                "raw_mean": raw,
                "shard_mean": shard,
                "difference": delta,
                "margin": MARGINS[metric],
                "inclusive_margin_pass": passed,
            }
        utility_rows.append(record)

    all_utility_passes = 0
    for row in utility:
        ndcg_delta = float(row["shard_ndcg10"]) - float(row["raw_ndcg10"])
        recall_delta = float(row["shard_recall100"]) - float(
            row["raw_recall100"]
        )
        all_utility_passes += int(
            inclusive_pass(ndcg_delta, MARGINS["ndcg10"])
            and inclusive_pass(recall_delta, MARGINS["recall100"])
        )

    partition_rows: list[dict[str, Any]] = []
    for prefix in PREFIXES:
        for partition in PARTITIONS:
            row = one(
                partitions,
                encoder="e5-small",
                prefix_design=prefix,
                d_pub=96,
                cells=64,
                partition_rule=partition,
                candidate_count=200,
            )
            partition_rows.append(
                {
                    "prefix_design": prefix,
                    "partition_rule": partition,
                    "cells": 64,
                    "candidate_count": 200,
                    "cell_size_cv": float(row["cell_size_cv"]),
                    "active_cells_mean": float(row["active_cells_mean"]),
                    "same_cell_true_nn10_mean": float(
                        row["same_cell_true_nn10_mean"]
                    ),
                }
            )

    exp32_selected = [
        row
        for row in hypotheses
        if int(row["candidate_count"]) in (200, 400)
    ]
    exp32_counts: dict[str, Any] = {}
    for candidate_count in (200, 400):
        rows_k = [
            row
            for row in exp32_selected
            if int(row["candidate_count"]) == candidate_count
        ]
        by_metric: dict[str, Any] = {}
        for metric in ("ndcg10", "recall100"):
            rows_m = [row for row in rows_k if row["metric"] == metric]
            inclusive = sum(
                inclusive_pass(float(row["mean_difference"]), float(row["margin"]))
                for row in rows_m
            )
            holm = sum(as_bool(row["noninferior_holm_fwer"]) for row in rows_m)
            by_metric[metric] = {
                "inclusive_margin_pass_count": inclusive,
                "holm_pass_count": holm,
                "total": len(rows_m),
            }
        exp32_counts[str(candidate_count)] = {
            "inclusive_margin_pass_count": sum(
                value["inclusive_margin_pass_count"] for value in by_metric.values()
            ),
            "holm_pass_count": sum(
                value["holm_pass_count"] for value in by_metric.values()
            ),
            "total": len(rows_k),
            "by_metric": by_metric,
        }

    return {
        "schema_version": 1,
        "derivation": {
            "inclusive_margin_rule": "difference >= -margin - tolerance",
            "inclusive_margin_tolerance": TOLERANCE,
            "source_scope": "frozen Experiment 31 and 32 CSV outputs",
        },
        "sources": {
            name: {"path": str(path.relative_to(ROOT)), "sha256": sha256(path)}
            for name, path in sorted(sources.items())
        },
        "exp31": {
            "utility_dpub96_k200": utility_rows,
            "all_utility_pass_count": all_utility_passes,
            "all_utility_total": len(utility),
            "all_utility_pass_definition": (
                "one utility row passes only if both nDCG@10 and Recall@100 "
                "differences satisfy their inclusive margins"
            ),
            "dpub96_k200_metric_pass_count": subset_metric_passes,
            "dpub96_k200_metric_total": len(PREFIXES) * 2,
            "dpub96_k200_metric_pass_definition": (
                "separate metric checks over three prefix designs and two metrics"
            ),
            "partition_context_dpub96_c64_k200": partition_rows,
            "alignment_r1": design_values,
        },
        "exp32": {
            "counts": exp32_counts,
            "all_k_inclusive_margin_pass_count": sum(
                value["inclusive_margin_pass_count"]
                for value in exp32_counts.values()
            ),
            "all_k_holm_pass_count": sum(
                value["holm_pass_count"] for value in exp32_counts.values()
            ),
            "all_k_total": sum(value["total"] for value in exp32_counts.values()),
            "k200_rows": forest_values,
        },
        "figures": {
            name: {"path": str(path.relative_to(ROOT)), "sha256": sha256(path)}
            for name, path in sorted(figure_paths.items())
        },
        "generator": {
            "path": str(Path(__file__).resolve().relative_to(ROOT)),
            "sha256": sha256(Path(__file__).resolve()),
            "matplotlib": mpl.__version__,
            "numpy": np.__version__,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp31", type=Path, default=DEFAULT_EXP31)
    parser.add_argument("--exp32", type=Path, default=DEFAULT_EXP32)
    parser.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    exp31 = args.exp31.resolve()
    exp32 = args.exp32.resolve()
    fig_dir = args.fig_dir.resolve()
    summary_path = args.summary.resolve()

    source_paths = {
        "exp31_utility": exp31 / "utility_summary.csv",
        "exp31_partition": exp31 / "partition_summary.csv",
        "exp31_alignment": exp31 / "alignment_summary.csv",
        "exp32_hypotheses": exp32 / "hypotheses.csv",
    }
    utility = read_csv(source_paths["exp31_utility"])
    partitions = read_csv(source_paths["exp31_partition"])
    alignment = read_csv(source_paths["exp31_alignment"])
    hypotheses = read_csv(source_paths["exp32_hypotheses"])

    design_path = fig_dir / "fig_design_ablation.pdf"
    forest_path = fig_dir / "fig_noninferiority.pdf"
    design_values = design_figure(alignment, design_path)
    forest_values = noninferiority_figure(hypotheses, forest_path)

    summary = summarize(
        utility,
        partitions,
        hypotheses,
        design_values,
        forest_values,
        source_paths,
        {"design_ablation": design_path, "noninferiority": forest_path},
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = summary_path.with_suffix(summary_path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(
            summary,
            stream,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        stream.write("\n")
    os.replace(temporary, summary_path)

    print(f"wrote {design_path}")
    print(f"wrote {forest_path}")
    print(f"wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
