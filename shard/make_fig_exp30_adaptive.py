"""Build the Experiment 30 adaptive-attack figure and compact audit summary.

The publication figure reads the frozen aggregate summary only.  The companion
JSON additionally checks row-level, manifest, provenance, and cached-array
integrity so that the values used in the figure remain tied to the full run.
All confidence intervals shown here are descriptive hierarchical bootstrap
intervals; the script performs no hypothesis test.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpecFromSubplotSpec


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "results" / "exp30_adaptive_semantic"
DEFAULT_FIGURE = ROOT / "paper" / "figs" / "fig_adaptive_semantic.pdf"
DEFAULT_SUMMARY = ROOT / "results" / "exp30_summary.json"

BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
DARK_GREY = "#4D4D4D"
LIGHT_GREY = "#D9DDE2"

CORE_METRICS = (
    "geometry_cosine",
    "residual_cosine",
    "top1_label_accuracy",
    "judge_top1_cosine",
    "judge_best_topk_cosine",
)
ALL_TARGET_METRICS = (
    "geometry_cosine",
    "residual_cosine",
    "top1_label_accuracy",
    "topk_label_purity",
    "same_label_mrr",
    "gtr_true_to_top1_cosine",
    "judge_top1_cosine",
    "judge_best_topk_cosine",
    "token_jaccard_top1",
)
POOLED_METHOD_ORDER = (
    "raw",
    "oracle_residual",
    "prefix_only",
    "unknown_key",
    "universal_prior",
    "ols_m8",
    "prior_null_ols_m8",
    "adaptive_cv_m8",
    "ols_m16",
    "prior_null_ols_m16",
    "adaptive_cv_m16",
    "ols_m32",
    "prior_null_ols_m32",
    "adaptive_cv_m32",
    "ols_m64",
    "prior_null_ols_m64",
    "adaptive_cv_m64",
)


def configure_matplotlib() -> None:
    """Use compact journal-safe typography and embedded TrueType fonts."""
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.2,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.6,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.6,
            "legend.fontsize": 7.4,
            "axes.linewidth": 0.75,
            "lines.linewidth": 1.65,
            "lines.markersize": 4.3,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"missing or empty CSV: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"empty CSV: {path}")
    return rows


def read_json(path: Path) -> Any:
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"missing or empty JSON: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def require_columns(
    rows: list[dict[str, str]], required: Iterable[str], source: Path
) -> None:
    missing = sorted(set(required) - set(rows[0]))
    if missing:
        raise ValueError(f"{source} is missing columns: {', '.join(missing)}")


def as_float(row: dict[str, str], column: str) -> float:
    value = float(row[column])
    if not np.isfinite(value):
        raise ValueError(f"non-finite {column}: {row[column]}")
    return value


def unique_row(
    rows: list[dict[str, str]], *, method: str, scope: str = "pooled_equal_geometry"
) -> dict[str, str]:
    selected = [
        row for row in rows if row["scope"] == scope and row["method"] == method
    ]
    if len(selected) != 1:
        raise ValueError(
            f"expected one row for scope={scope}, method={method}; found {len(selected)}"
        )
    return selected[0]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(value: str) -> str:
    normalized = re.sub(
        r"\s+", " ", html.unescape(str(value)).replace("\\", " ")
    ).strip()
    tokens = re.findall(r"[a-z0-9]+", normalized.lower())
    return hashlib.sha256(" ".join(tokens).encode("utf-8")).hexdigest()


def finite_array_audit(path: Path) -> dict[str, Any]:
    if path.suffix == ".npy":
        array = np.load(path, mmap_mode="r")
        finite = True
        for start in range(0, len(array), 5000):
            finite = finite and bool(np.isfinite(array[start : start + 5000]).all())
        return {
            "shape": list(array.shape),
            "dtype": str(array.dtype),
            "all_finite": finite,
        }
    archive = np.load(path)
    return {
        key: {
            "shape": list(archive[key].shape),
            "dtype": str(archive[key].dtype),
            "all_finite": bool(np.isfinite(archive[key]).all()),
        }
        for key in archive.files
    }


def interval(row: dict[str, str], metric: str) -> tuple[float, float, float]:
    mean = as_float(row, f"{metric}_mean")
    low = as_float(row, f"{metric}_ci_low")
    high = as_float(row, f"{metric}_ci_high")
    if not low <= mean <= high:
        raise ValueError(f"point estimate outside CI for {row['method']} / {metric}")
    return mean, low, high


def polish(ax: plt.Axes, *, grid_axis: str = "both") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, color=LIGHT_GREY, linewidth=0.65, alpha=0.9)
    ax.set_axisbelow(True)


def panel_label(
    ax: plt.Axes, label: str, x: float = -0.13, y: float = 1.08
) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=10,
        fontweight="bold",
        ha="left",
        va="top",
    )


def build_figure(summary_rows: list[dict[str, str]], output: Path) -> None:
    methods = {
        "Minimum-norm OLS": ("ols_m", BLUE, "o", "-"),
        "Prior-null OLS": ("prior_null_ols_m", ORANGE, "s", "--"),
        "Adaptive CV": ("adaptive_cv_m", GREEN, "^", "-"),
    }
    budgets = np.array([8, 16, 32, 64], dtype=float)

    fig = plt.figure(figsize=(7.15, 3.15))
    outer = fig.add_gridspec(
        1,
        2,
        width_ratios=(1.50, 1.0),
        left=0.075,
        right=0.995,
        bottom=0.21,
        top=0.87,
        wspace=0.33,
    )

    ax = fig.add_subplot(outer[0])
    for label, (prefix, colour, marker, linestyle) in methods.items():
        points = [
            interval(unique_row(summary_rows, method=f"{prefix}{int(m)}"), "residual_cosine")
            for m in budgets
        ]
        means = np.array([point[0] for point in points])
        lows = np.array([point[1] for point in points])
        highs = np.array([point[2] for point in points])
        ax.plot(
            budgets,
            means,
            color=colour,
            marker=marker,
            linestyle=linestyle,
            label=label,
            zorder=3,
        )
        ax.fill_between(budgets, lows, highs, color=colour, alpha=0.10, linewidth=0)
    ax.set_xscale("log", base=2)
    ax.set_xticks(budgets, [str(int(value)) for value in budgets])
    ax.set_xlim(7.2, 71)
    ax.set_ylim(0, 0.60)
    ax.set_xlabel("Known plaintext pairs in the cell, $m$")
    ax.set_ylabel("Residual cosine to native residual")
    ax.set_title("Residual recovery under in-cell disclosure")
    ax.legend(frameon=False, loc="upper left", handlelength=2.2)
    polish(ax)
    panel_label(ax, "a")

    nested = GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[1], height_ratios=(1, 1), hspace=0.66
    )
    semantic_methods = (
        ("raw", "Raw", DARK_GREY, "o"),
        ("prefix_only", "Prefix", BLUE, "s"),
        ("unknown_key", "Unknown\nkey", ORANGE, "D"),
        ("adaptive_cv_m64", "Adaptive\n$m=64$", GREEN, "^"),
    )
    x = np.arange(len(semantic_methods))

    class_ax = fig.add_subplot(nested[0])
    judge_ax = fig.add_subplot(nested[1])
    for current_ax, metric, title, ylabel, ylim in (
        (
            class_ax,
            "top1_label_accuracy",
            "Disjoint-reference class recovery",
            "Top-1 accuracy",
            (0.55, 0.86),
        ),
        (
            judge_ax,
            "judge_top1_cosine",
            "Independent MPNet semantic judge",
            "Top-1 cosine",
            (0.58, 0.72),
        ),
    ):
        for index, (method, _label, colour, marker) in enumerate(semantic_methods):
            mean, low, high = interval(unique_row(summary_rows, method=method), metric)
            current_ax.errorbar(
                index,
                mean,
                yerr=np.array([[mean - low], [high - mean]]),
                color=colour,
                marker=marker,
                markeredgecolor="white",
                markeredgewidth=0.45,
                markersize=5.2,
                capsize=2.4,
                elinewidth=1.15,
                linestyle="none",
                zorder=3,
            )
        raw_mean = interval(unique_row(summary_rows, method="raw"), metric)[0]
        current_ax.axhline(
            raw_mean, color=DARK_GREY, linestyle=":", linewidth=0.9, alpha=0.62
        )
        current_ax.set_xlim(-0.45, len(semantic_methods) - 0.55)
        current_ax.set_ylim(*ylim)
        current_ax.set_ylabel(ylabel)
        current_ax.set_title(title, pad=3)
        current_ax.set_xticks(x)
        polish(current_ax, grid_axis="y")

    class_ax.tick_params(axis="x", bottom=False, labelbottom=False)
    judge_ax.set_xticklabels([item[1] for item in semantic_methods], linespacing=0.9)
    panel_label(class_ax, "b", x=-0.31, y=1.17)

    fig.text(
        0.535,
        0.035,
        "Bands and whiskers: descriptive 95% hierarchical cell-then-target bootstrap CIs; no hypothesis test.",
        ha="center",
        va="bottom",
        fontsize=6.8,
        color="#5B6573",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output,
        bbox_inches="tight",
        pad_inches=0.035,
        metadata={
            "Title": "Experiment 30 adaptive recovery and semantic leakage",
            "Creator": "shard/make_fig_exp30_adaptive.py",
            "CreationDate": None,
            "ModDate": None,
        },
    )
    plt.close(fig)


def build_audit_summary(
    results_dir: Path,
    summary_rows: list[dict[str, str]],
    output: Path,
    exp29_corpus_override: Path | None,
) -> None:
    required = {
        name: results_dir / name
        for name in (
            "config.json",
            "geometry_diagnostics.json",
            "paired_deltas.csv",
            "paired_deltas.json",
            "per_target.csv",
            "per_target.json",
            "provenance.json",
            "reference_all_mpnet.npy",
            "reference_gtr_base.npy",
            "reference_manifest.csv",
            "protected_ag_all_mpnet.npz",
            "runtime.json",
            "summary.csv",
            "summary.json",
        )
    }
    missing = [name for name, path in required.items() if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise FileNotFoundError(f"missing or empty Exp30 outputs: {', '.join(missing)}")

    per_target = read_csv(required["per_target.csv"])
    paired = read_csv(required["paired_deltas.csv"])
    reference = read_csv(required["reference_manifest.csv"])
    config = read_json(required["config.json"])
    geometry = read_json(required["geometry_diagnostics.json"])
    provenance = read_json(required["provenance.json"])
    runtime = read_json(required["runtime.json"])

    require_columns(
        per_target,
        (
            "geometry_id",
            "cell",
            "method",
            "known_pairs",
            "target_corpus_index",
            "target_text_sha256",
            "top1_reference_text_sha256",
            "adaptive_selection",
            *ALL_TARGET_METRICS,
        ),
        required["per_target.csv"],
    )
    require_columns(
        reference,
        ("label", "normalized_text_sha256"),
        required["reference_manifest.csv"],
    )
    require_columns(
        paired,
        (
            "scope",
            "method",
            "comparator",
            "n_paired_rows",
            *(
                f"{metric}_delta_{suffix}"
                for metric in ALL_TARGET_METRICS
                for suffix in ("mean", "ci_low", "ci_high")
            ),
        ),
        required["paired_deltas.csv"],
    )

    for row in per_target:
        for metric in ALL_TARGET_METRICS:
            as_float(row, metric)
    for row in summary_rows:
        for metric in ALL_TARGET_METRICS:
            interval(row, metric)
    paired_intervals_valid = True
    for row in paired:
        for metric in ALL_TARGET_METRICS:
            mean = as_float(row, f"{metric}_delta_mean")
            low = as_float(row, f"{metric}_delta_ci_low")
            high = as_float(row, f"{metric}_delta_ci_high")
            paired_intervals_valid = paired_intervals_valid and low <= mean <= high

    key_fields = ("geometry_id", "cell", "target_corpus_index")
    target_keys = {
        tuple(row[field] for field in key_fields)
        for row in per_target
    }
    target_hashes = {row["target_text_sha256"] for row in per_target}
    methods = sorted({row["method"] for row in per_target})
    method_counts = Counter(row["method"] for row in per_target)
    geometry_targets = Counter(
        key[0] for key in target_keys
    )
    eligible_cells = {
        (row["geometry_id"], row["cell"]) for row in per_target
    }
    geometry_cells = Counter(key[0] for key in eligible_cells)

    reference_hashes = {row["normalized_text_sha256"] for row in reference}
    class_counts = Counter(int(row["label"]) for row in reference)

    exp29_corpus = exp29_corpus_override
    if exp29_corpus is None:
        exp29_corpus = Path(provenance["source_sha256"]["exp29_corpus"]["path"])
    if not exp29_corpus.is_file():
        raise FileNotFoundError(
            "Exp29 corpus required for independent disjointness audit; "
            f"not found: {exp29_corpus}"
        )
    protected_hashes: set[str] = set()
    protected_rows = 0
    with exp29_corpus.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record["source"] == "ag_news":
                protected_rows += 1
                protected_hashes.add(canonical_hash(record["original"]))

    current_exp30 = ROOT / "shard" / "exp30_adaptive_semantic.py"
    exp30_hash = sha256(current_exp30)
    recorded_exp30_hash = provenance["source_sha256"]["script"]["sha256"]
    source_hash_match = exp30_hash == recorded_exp30_hash
    exp29_hash = sha256(exp29_corpus)
    exp29_hash_match = (
        exp29_hash == provenance["source_sha256"]["exp29_corpus"]["sha256"]
    )

    adaptive_decisions: dict[str, dict[str, int]] = {}
    seen_decisions: set[tuple[str, str, str, str]] = set()
    for row in per_target:
        if not row["method"].startswith("adaptive_cv_m"):
            continue
        decision_key = (
            row["geometry_id"],
            row["cell"],
            row["known_pairs"],
            row["adaptive_selection"],
        )
        seen_decisions.add(decision_key)
    for _geometry_id, _cell, known_pairs, selection in sorted(seen_decisions):
        budget = f"m{known_pairs}"
        adaptive_decisions.setdefault(
            budget, {"ols": 0, "prior_null_ols": 0, "prior_ridge": 0}
        )
        adaptive_decisions[budget][selection] += 1

    pooled: dict[str, Any] = {}
    for method in POOLED_METHOD_ORDER:
        row = unique_row(summary_rows, method=method)
        pooled[method] = {
            "known_pairs": int(row["known_pairs"]),
            "n_rows": int(row["n_rows"]),
            "n_cells": int(row["n_cells"]),
            "interval": row["interval"],
            "metrics": {
                metric: dict(
                    zip(("mean", "ci_low", "ci_high"), interval(row, metric))
                )
                for metric in CORE_METRICS
            },
        }

    exact_hash_overlaps = sum(
        row["target_text_sha256"] == row["top1_reference_text_sha256"]
        for row in per_target
    )
    json_csv_lengths = {
        "per_target": {
            "csv": len(per_target),
            "json": len(read_json(required["per_target.json"])),
        },
        "summary": {
            "csv": len(summary_rows),
            "json": len(read_json(required["summary.json"])),
        },
        "paired_deltas": {
            "csv": len(paired),
            "json": len(read_json(required["paired_deltas.json"])),
        },
    }
    array_audits = {
        "reference_gtr_base": finite_array_audit(
            required["reference_gtr_base.npy"]
        ),
        "reference_all_mpnet": finite_array_audit(
            required["reference_all_mpnet.npy"]
        ),
        "protected_ag_all_mpnet": finite_array_audit(
            required["protected_ag_all_mpnet.npz"]
        ),
    }
    expected_reference_shape = [len(reference), 768]
    expected_protected_shape = [protected_rows, 768]
    arrays_valid = (
        array_audits["reference_gtr_base"]["shape"] == expected_reference_shape
        and array_audits["reference_gtr_base"]["all_finite"]
        and array_audits["reference_all_mpnet"]["shape"] == expected_reference_shape
        and array_audits["reference_all_mpnet"]["all_finite"]
        and array_audits["protected_ag_all_mpnet"]["indices"]["shape"]
        == [protected_rows]
        and array_audits["protected_ag_all_mpnet"]["indices"]["all_finite"]
        and array_audits["protected_ag_all_mpnet"]["embeddings"]["shape"]
        == expected_protected_shape
        and array_audits["protected_ag_all_mpnet"]["embeddings"]["all_finite"]
    )
    method_target_keys = {
        method: {
            tuple(row[field] for field in key_fields)
            for row in per_target
            if row["method"] == method
        }
        for method in methods
    }
    one_row_per_method_target = (
        len(
            {
                (row["method"], *(row[field] for field in key_fields))
                for row in per_target
            }
        )
        == len(per_target)
        and all(keys == target_keys for keys in method_target_keys.values())
    )
    expected_per_class = len(reference) // 4
    raw_oracle_deviation = {
        method: {
            metric: max(
                abs(as_float(row, metric) - 1.0)
                for row in per_target
                if row["method"] == method
            )
            for metric in ("geometry_cosine", "residual_cosine")
        }
        for method in ("raw", "oracle_residual")
    }

    all_checks = {
        "required_outputs_nonempty": True,
        "runtime_completed": runtime.get("status") == "completed",
        "exp30_source_hash_matches_provenance": source_hash_match,
        "exp29_corpus_hash_matches_provenance": exp29_hash_match,
        "reference_hashes_unique": len(reference_hashes) == len(reference),
        "reference_classes_exactly_balanced": class_counts
        == Counter({label: expected_per_class for label in range(4)}),
        "reference_protected_hash_overlap_is_zero": not (reference_hashes & protected_hashes),
        "target_top1_exact_hash_overlap_is_zero": exact_hash_overlaps == 0,
        "per_target_metrics_all_finite": True,
        "summary_metrics_all_finite_and_point_inside_ci": True,
        "paired_metrics_all_finite_and_point_inside_ci": paired_intervals_valid,
        "embedding_arrays_have_expected_shapes_and_are_finite": arrays_valid,
        "csv_json_row_counts_match": all(
            value["csv"] == value["json"] for value in json_csv_lengths.values()
        ),
        "one_row_per_method_target": one_row_per_method_target,
        "raw_and_oracle_unit_cosines_within_float32_tolerance": all(
            deviation <= 3e-7
            for metrics in raw_oracle_deviation.values()
            for deviation in metrics.values()
        ),
    }
    if not all(all_checks.values()):
        failed = [name for name, passed in all_checks.items() if not passed]
        raise ValueError(f"Exp30 integrity audit failed: {', '.join(failed)}")

    data = {
        "schema_version": 1,
        "experiment": "exp30_adaptive_semantic",
        "status": "completed_and_validated",
        "scope": "pooled_equal_geometry",
        "interval_note": (
            "Descriptive 95% hierarchical cell-then-target bootstrap intervals; "
            "no hypothesis test or universal claim."
        ),
        "runtime": runtime,
        "protocol": {
            "profile": config["profile"],
            "reference_rows_requested": config["n_reference"],
            "targets_per_eligible_cell": config["n_targets_per_cell"],
            "known_pairs": config["known_pairs_parsed"],
            "geometries": config["geometries_parsed"],
            "bootstrap_reps": config["bootstrap_reps"],
            "disjointness_rule": config["disjointness_rule"],
            "threat_model_grant": config["threat_model_grant"],
        },
        "counts": {
            "reference_rows": len(reference),
            "reference_unique_hashes": len(reference_hashes),
            "reference_class_counts": {
                str(label): class_counts[label] for label in sorted(class_counts)
            },
            "protected_ag_news_rows": protected_rows,
            "protected_ag_news_unique_hashes": len(protected_hashes),
            "reference_protected_exact_hash_overlap": len(
                reference_hashes & protected_hashes
            ),
            "train_rows_removed_cross_split": provenance[
                "n_train_rows_removed_by_cross_split_hash_filter"
            ],
            "train_rows_removed_within_train_dedup": provenance[
                "n_train_rows_removed_by_within_train_hash_deduplication"
            ],
            "geometries": len(geometry),
            "eligible_cells": len(eligible_cells),
            "eligible_cells_by_geometry": dict(sorted(geometry_cells.items())),
            "target_observations": len(target_keys),
            "target_observations_by_geometry": dict(sorted(geometry_targets.items())),
            "unique_target_documents": len(target_hashes),
            "cross_geometry_repeated_target_observations": len(target_keys)
            - len(target_hashes),
            "methods": len(methods),
            "method_names": methods,
            "rows_per_method": dict(sorted(method_counts.items())),
            "per_target_rows": len(per_target),
            "summary_rows": len(summary_rows),
            "paired_delta_rows": len(paired),
            "target_top1_exact_hash_overlap_rows": exact_hash_overlaps,
            "adaptive_cv_cell_decisions": adaptive_decisions,
        },
        "pooled_equal_geometry": pooled,
        "integrity": {
            "all_checks_passed": True,
            "checks": all_checks,
            "csv_json_row_counts": json_csv_lengths,
            "source_sha256": {
                "figure_script": sha256(Path(__file__)),
                "exp30_script_actual": exp30_hash,
                "exp30_script_recorded": recorded_exp30_hash,
                "exp29_corpus_actual": exp29_hash,
                "aggregate_inputs": {
                    name: sha256(required[name])
                    for name in (
                        "config.json",
                        "geometry_diagnostics.json",
                        "paired_deltas.csv",
                        "per_target.csv",
                        "provenance.json",
                        "reference_manifest.csv",
                        "runtime.json",
                        "summary.csv",
                    )
                },
            },
            "embedding_arrays": array_audits,
            "raw_oracle_max_absolute_deviation_from_unit_cosine": raw_oracle_deviation,
            "gtr_exp29_compatibility": {
                "mean_cosine": provenance["embedding_cache"][
                    "gtr_exp29_compatibility_mean_cosine"
                ],
                "minimum_cosine": provenance["embedding_cache"][
                    "gtr_exp29_compatibility_min_cosine"
                ],
            },
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False)
        + "\n",
        encoding="utf-8",
        newline="\n",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate the Exp30 adaptive/semantic vector figure and audit JSON."
    )
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--figure-out", type=Path, default=DEFAULT_FIGURE)
    parser.add_argument("--summary-out", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument(
        "--exp29-corpus",
        type=Path,
        default=None,
        help="Optional override used only for the independent train/test hash audit.",
    )
    args = parser.parse_args()

    summary_source = args.results_dir / "summary.csv"
    summary_rows = read_csv(summary_source)
    require_columns(
        summary_rows,
        (
            "scope",
            "method",
            "known_pairs",
            "n_rows",
            "n_cells",
            "interval",
            *(
                f"{metric}_{suffix}"
                for metric in ALL_TARGET_METRICS
                for suffix in ("mean", "ci_low", "ci_high")
            ),
        ),
        summary_source,
    )
    configure_matplotlib()
    build_figure(summary_rows, args.figure_out)
    build_audit_summary(
        args.results_dir,
        summary_rows,
        args.summary_out,
        args.exp29_corpus,
    )
    print(f"wrote vector figure: {args.figure_out}")
    print(f"wrote validated summary: {args.summary_out}")


if __name__ == "__main__":
    main()
