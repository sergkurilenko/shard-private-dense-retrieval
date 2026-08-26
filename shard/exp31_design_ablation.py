"""Experiment 31: partition and public-prefix design ablation for SHARD.

The experiment tests whether SHARD's utility/leakage/compartmentalisation
story is specific to variance-ordered PCA plus unconstrained k-means.

Public-prefix designs
---------------------
``pca``
    Variance-ordered PCA, the manuscript design.
``task_ordered``
    The same orthogonal PCA axes reordered using positive-vs-negative
    contribution margins on a disjoint calibration-query split.
``random``
    A seeded Haar orthogonal basis, independent of the data.

Partition rules
---------------
``kmeans``
    Mini-batch k-means on the public prefix.
``balanced_kmeans``
    The same centroids followed by deterministic capacity-constrained
    reassignment; cell sizes differ by at most one.
``random_balanced``
    A semantics-free balanced assignment control.

For every requested design, prefix size and cell count, the script reports:

* held-out self-retrieval nDCG@10, Recall@100 and raw top-10 agreement after
  prefix routing plus exact full-space reranking;
* public-prefix top-10 neighbour overlap;
* cell imbalance, active cells per shortlist, and same-cell neighbour leakage;
* a minimum-norm OLS alignment attack.  The attack is evaluated without
  explicitly materialising secret keys: for any orthogonal cell key, OLS
  reconstruction is exactly projection onto the row span of the same-cell
  known residuals.  This makes the ablation key-realisation invariant.

Large embedding arrays are read from ``SHARD_DATA`` (or ``--data-root``).
No model download or re-encoding is performed.

Full run:

    python shard/exp31_design_ablation.py \
      --data-root /path/to/corpus_cache

Fast end-to-end smoke run:

    python shard/exp31_design_ablation.py \
      --data-root /path/to/corpus_cache --smoke
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from sklearn.cluster import MiniBatchKMeans


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "results" / "exp31_design_ablation"
DEFAULT_DATA = Path(
    os.environ.get(
        "SHARD_DATA",
        str(ROOT / "data" / "corpus_cache"),
    )
)
ENCODERS = {
    "e5-small": (
        "E_docs_e5small_1000000.npy",
        "E_queries_e5small_self_q500.npy",
    ),
    "e5-base": (
        "E_docs_e5base_1000000.npy",
        "E_queries_e5base_self_q500.npy",
    ),
}


def parse_csv(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def parse_int_csv(value: str) -> list[int]:
    return [int(part) for part in parse_csv(value)]


def parse_float_csv(value: str) -> list[float]:
    return [float(part) for part in parse_csv(value)]


def stable_seed(base: int, *parts: object) -> int:
    payload = "|".join(map(str, (base, *parts))).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2**32)


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    os.replace(temporary, path)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty result table: {path}")
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for field in row:
            if field not in seen:
                fields.append(field)
                seen.add(field)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def sha256_file(path: Path, block_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def file_manifest(path: Path, hash_input: bool) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"required input is missing: {path}")
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
        "sha256": sha256_file(path) if hash_input else None,
    }


def git_revision() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None


class Logger:
    def __init__(self, path: Path):
        self.path = path

    def __call__(self, message: str) -> None:
        stamp = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        line = f"{stamp} {message}"
        print(line, flush=True)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")


def deterministic_topk(scores: np.ndarray, k: int) -> np.ndarray:
    """Descending float score, then ascending row index, including boundary ties."""

    values = np.asarray(scores)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("top-k input must be a non-empty vector")
    if not np.all(np.isfinite(values)):
        raise ValueError("top-k input contains non-finite scores")
    k = min(int(k), values.size)
    if k <= 0:
        raise ValueError("k must be positive")
    if k == values.size:
        ids = np.arange(values.size, dtype=np.int64)
        return ids[np.lexsort((ids, -values))]

    partition = np.argpartition(-values, k - 1)[:k]
    boundary = float(np.min(values[partition]))
    strict = np.flatnonzero(values > boundary)
    ties = np.flatnonzero(values == boundary)
    need = k - len(strict)
    selected = np.concatenate([strict, ties[:need]]).astype(np.int64, copy=False)
    return selected[np.lexsort((selected, -values[selected]))]


def random_orthogonal(dimension: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    matrix = rng.standard_normal((dimension, dimension))
    q, r = np.linalg.qr(matrix)
    q *= np.where(np.diag(r) >= 0.0, 1.0, -1.0)
    return q.astype(np.float32)


def fit_pca(
    documents: np.ndarray,
    fit_rows: int,
    seed: int,
    chunk: int,
    log: Logger,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    mean = documents.mean(axis=0, dtype=np.float64)
    n, dimension = documents.shape
    fit_rows = min(n, fit_rows)
    rng = np.random.default_rng(seed)
    selected = (
        np.arange(n, dtype=np.int64)
        if fit_rows == n
        else np.sort(rng.choice(n, size=fit_rows, replace=False))
    )
    covariance = np.zeros((dimension, dimension), dtype=np.float64)
    log(f"PCA covariance n_fit={fit_rows:,} d={dimension}")
    for start in range(0, fit_rows, chunk):
        rows = documents[selected[start : start + chunk]].astype(np.float64)
        rows -= mean
        covariance += rows.T @ rows
    covariance /= max(1, fit_rows)
    eigenvalues, basis = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    basis = basis[:, order]
    eigenvalues = eigenvalues[order]
    diagnostics = {
        "fit_rows": int(fit_rows),
        "orthogonality_max_abs_float64": float(
            np.max(np.abs(basis.T @ basis - np.eye(dimension)))
        ),
        "top_eigenvalues": [float(value) for value in eigenvalues[:10]],
    }
    return mean.astype(np.float32), basis.astype(np.float32), diagnostics


def choose_pool(
    document_store: np.ndarray,
    query_store: np.ndarray,
    n_pool: int,
    n_queries: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample a pool that always contains every selected query's positive row."""

    n_total = len(document_store)
    if n_pool > n_total:
        raise ValueError(f"n_pool={n_pool} exceeds document store size {n_total}")
    all_positive_ids = np.random.default_rng(42).choice(
        n_total, size=len(query_store), replace=False
    )
    rng = np.random.default_rng(seed)
    query_indices = np.sort(
        rng.choice(len(query_store), size=min(n_queries, len(query_store)), replace=False)
    )
    positive_ids = all_positive_ids[query_indices]
    if len(positive_ids) > n_pool:
        raise ValueError("pool is smaller than the number of required positives")

    available = np.ones(n_total, dtype=bool)
    available[positive_ids] = False
    candidates = np.flatnonzero(available)
    extras = rng.choice(
        candidates, size=n_pool - len(positive_ids), replace=False
    )
    pool_ids = np.concatenate([positive_ids, extras])
    rng.shuffle(pool_ids)
    pool_lookup = {int(global_id): index for index, global_id in enumerate(pool_ids)}
    positive_positions = np.asarray(
        [pool_lookup[int(global_id)] for global_id in positive_ids], dtype=np.int64
    )
    documents = np.asarray(document_store[pool_ids], dtype=np.float32)
    queries = np.asarray(query_store[query_indices], dtype=np.float32)
    return documents, queries, positive_positions, pool_ids


def task_axis_order(
    scoring_queries: np.ndarray,
    document_coordinates: np.ndarray,
    positive_positions: np.ndarray,
    calibration_indices: np.ndarray,
    negatives: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Order orthogonal axes by held-out positive-vs-negative score contribution."""

    if len(calibration_indices) == 0:
        raise ValueError("task ordering needs at least one calibration query")
    rng = np.random.default_rng(seed)
    n_documents = len(document_coordinates)
    axis_scores = np.zeros(document_coordinates.shape[1], dtype=np.float64)
    for query_index in calibration_indices:
        positive = int(positive_positions[query_index])
        draws = rng.integers(0, n_documents - 1, size=negatives)
        draws += draws >= positive
        contrast = (
            document_coordinates[positive].astype(np.float64)
            - document_coordinates[draws].mean(axis=0, dtype=np.float64)
        )
        axis_scores += scoring_queries[query_index].astype(np.float64) * contrast
    axis_scores /= len(calibration_indices)
    axes = np.arange(len(axis_scores), dtype=np.int64)
    order = np.lexsort((axes, -axis_scores))
    return order, axis_scores


def split_query_indices(
    count: int, calibration_fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    if count < 2:
        raise ValueError("at least two queries are required")
    if not 0.0 < calibration_fraction < 1.0:
        raise ValueError("calibration_fraction must lie in (0,1)")
    rng = np.random.default_rng(seed)
    order = rng.permutation(count)
    n_calibration = max(1, min(count - 1, int(round(count * calibration_fraction))))
    return np.sort(order[:n_calibration]), np.sort(order[n_calibration:])


def query_metrics(order: np.ndarray, positive: int) -> tuple[float, float]:
    position = np.flatnonzero(order == positive)
    if position.size == 0:
        return 0.0, 0.0
    rank = int(position[0])
    ndcg10 = 1.0 / math.log2(rank + 2.0) if rank < 10 else 0.0
    recall100 = float(rank < 100)
    return ndcg10, recall100


def evaluate_prefix_utility(
    documents: np.ndarray,
    queries: np.ndarray,
    positive_positions: np.ndarray,
    eval_indices: np.ndarray,
    mean: np.ndarray,
    basis: np.ndarray,
    document_coordinates: np.ndarray,
    d_pub: int,
    candidate_counts: list[int],
    query_batch: int,
    log: Logger,
) -> tuple[list[dict[str, Any]], dict[int, np.ndarray], dict[str, np.ndarray]]:
    max_candidates = min(max(candidate_counts), len(documents))
    effective = sorted({min(value, len(documents)) for value in candidate_counts})
    rows: dict[int, dict[str, list[float]]] = {
        count: {
            "raw_ndcg10": [],
            "raw_recall100": [],
            "shard_ndcg10": [],
            "shard_recall100": [],
            "top10_agreement": [],
        }
        for count in effective
    }
    candidate_sets = {
        count: np.empty((len(eval_indices), count), dtype=np.int64)
        for count in effective
    }
    per_query: dict[str, list[float]] = {
        f"kc{count}__ndcg10_difference": [] for count in effective
    }
    per_query.update(
        {f"kc{count}__recall100_difference": [] for count in effective}
    )

    scoring_queries = queries @ basis
    routing_queries = (queries - mean) @ basis
    for batch_start in range(0, len(eval_indices), query_batch):
        batch_indices = eval_indices[batch_start : batch_start + query_batch]
        raw_batch = queries[batch_indices] @ documents.T
        route_batch = (
            routing_queries[batch_indices, :d_pub]
            @ document_coordinates[:, :d_pub].T
        )
        for local, query_index in enumerate(batch_indices):
            output_index = batch_start + local
            raw_order = deterministic_topk(raw_batch[local], 100)
            raw_metric = query_metrics(
                raw_order, int(positive_positions[query_index])
            )
            candidates_max = deterministic_topk(
                route_batch[local], max_candidates
            )
            for count in effective:
                candidates = candidates_max[:count]
                candidate_sets[count][output_index] = candidates
                # Full orthogonal reranking is rank-equivalent to raw scoring.
                reranked = candidates[
                    deterministic_topk(raw_batch[local, candidates], min(100, count))
                ]
                shard_metric = query_metrics(
                    reranked, int(positive_positions[query_index])
                )
                agreement = len(
                    set(map(int, raw_order[:10])).intersection(map(int, reranked[:10]))
                ) / 10.0
                rows[count]["raw_ndcg10"].append(raw_metric[0])
                rows[count]["raw_recall100"].append(raw_metric[1])
                rows[count]["shard_ndcg10"].append(shard_metric[0])
                rows[count]["shard_recall100"].append(shard_metric[1])
                rows[count]["top10_agreement"].append(agreement)
                per_query[f"kc{count}__ndcg10_difference"].append(
                    shard_metric[0] - raw_metric[0]
                )
                per_query[f"kc{count}__recall100_difference"].append(
                    shard_metric[1] - raw_metric[1]
                )
        log(
            f"    utility queries {batch_start + 1}-"
            f"{min(batch_start + query_batch, len(eval_indices))}/{len(eval_indices)}"
        )

    summary = []
    for count in effective:
        values = rows[count]
        summary.append(
            {
                "candidate_count": int(count),
                "queries": int(len(eval_indices)),
                **{
                    key: float(np.mean(metric_values))
                    for key, metric_values in values.items()
                },
            }
        )
    return (
        summary,
        candidate_sets,
        {
            key: np.asarray(values, dtype=np.float32)
            for key, values in per_query.items()
        },
    )


def top_neighbours(
    coordinates: np.ndarray, probes: np.ndarray, k: int, chunk: int
) -> np.ndarray:
    result = np.empty((len(probes), k), dtype=np.int64)
    for start in range(0, len(probes), chunk):
        batch = probes[start : start + chunk]
        scores = coordinates[batch] @ coordinates.T
        for local, probe in enumerate(batch):
            scores[local, int(probe)] = np.finfo(scores.dtype).min
            result[start + local] = deterministic_topk(scores[local], k)
    return result


def neighbour_overlap(reference: np.ndarray, observed: np.ndarray) -> np.ndarray:
    if reference.shape != observed.shape:
        raise ValueError("neighbour arrays must have equal shapes")
    return np.asarray(
        [
            len(set(map(int, left)).intersection(map(int, right))) / len(left)
            for left, right in zip(reference, observed)
        ],
        dtype=np.float64,
    )


def fit_kmeans_labels(
    prefix: np.ndarray,
    cells: int,
    seed: int,
    batch_size: int,
    max_iter: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    started = time.perf_counter()
    model = MiniBatchKMeans(
        n_clusters=cells,
        random_state=seed,
        n_init=1,
        batch_size=min(batch_size, len(prefix)),
        max_iter=max_iter,
        reassignment_ratio=0.0,
    )
    labels = model.fit_predict(prefix).astype(np.int32)
    return labels, np.asarray(model.cluster_centers_, dtype=np.float32), (
        time.perf_counter() - started
    )


def capacity_balanced_labels(
    prefix: np.ndarray, centroids: np.ndarray, vanilla_labels: np.ndarray
) -> tuple[np.ndarray, float]:
    """Greedy nearest-centroid assignment with capacities differing by <= 1."""

    started = time.perf_counter()
    n, cells = len(prefix), len(centroids)
    prefix_norm = np.sum(np.square(prefix), axis=1, dtype=np.float32)
    centroid_norm = np.sum(np.square(centroids), axis=1, dtype=np.float32)
    distances = (
        prefix_norm[:, None]
        + centroid_norm[None, :]
        - 2.0 * (prefix @ centroids.T)
    )
    if cells > np.iinfo(np.uint16).max:
        raise ValueError("balanced assignment supports at most 65535 cells")
    preferences = np.argsort(distances, axis=1, kind="stable").astype(
        np.uint16, copy=False
    )
    if cells == 1:
        confidence = np.zeros(n, dtype=np.float32)
    else:
        confidence = (
            np.take_along_axis(distances, preferences[:, 1:2], axis=1)[:, 0]
            - np.take_along_axis(distances, preferences[:, :1], axis=1)[:, 0]
        )
    row_ids = np.arange(n, dtype=np.int64)
    assignment_order = np.lexsort((row_ids, -confidence))

    capacities = np.full(cells, n // cells, dtype=np.int64)
    remainder = n % cells
    vanilla_sizes = np.bincount(vanilla_labels, minlength=cells)
    extra_order = np.lexsort(
        (np.arange(cells, dtype=np.int64), -vanilla_sizes)
    )
    capacities[extra_order[:remainder]] += 1
    remaining = capacities.copy()
    labels = np.empty(n, dtype=np.int32)
    for row in assignment_order:
        for cell_raw in preferences[row]:
            cell = int(cell_raw)
            if remaining[cell] > 0:
                labels[row] = cell
                remaining[cell] -= 1
                break
        else:
            raise AssertionError("capacity-balanced assignment exhausted all cells")
    if np.any(remaining != 0):
        raise AssertionError("capacity-balanced assignment did not fill capacities")
    return labels, time.perf_counter() - started


def random_balanced_labels(n: int, cells: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(n)
    labels = np.empty(n, dtype=np.int32)
    labels[permutation] = np.arange(n, dtype=np.int64) % cells
    return labels


def partition_diagnostics(labels: np.ndarray, cells: int) -> dict[str, float]:
    counts = np.bincount(labels, minlength=cells).astype(np.float64)
    if np.any(counts == 0):
        empty = int(np.count_nonzero(counts == 0))
    else:
        empty = 0
    mean = float(counts.mean())
    sorted_counts = np.sort(counts)
    index = np.arange(1, cells + 1, dtype=np.float64)
    gini = (
        float(
            np.sum((2.0 * index - cells - 1.0) * sorted_counts)
            / (cells * np.sum(sorted_counts))
        )
        if np.sum(sorted_counts) > 0
        else 0.0
    )
    return {
        "cell_size_min": int(counts.min()),
        "cell_size_median": float(np.median(counts)),
        "cell_size_max": int(counts.max()),
        "cell_size_cv": float(counts.std() / mean) if mean > 0.0 else 0.0,
        "cell_size_gini": gini,
        "empty_cells": empty,
    }


def span_projection_attack(
    residual: np.ndarray,
    labels: np.ndarray,
    anchor_ids: np.ndarray,
    target_ids: np.ndarray,
    gallery_ids: np.ndarray,
    rank_rtol: float,
) -> dict[str, float]:
    """Evaluate key-invariant minimum-norm OLS via same-cell row spans."""

    target_labels = labels[target_ids]
    anchor_labels = labels[anchor_ids]
    predictions = np.zeros(
        (len(target_ids), residual.shape[1]), dtype=np.float64
    )
    ranks = np.zeros(len(target_ids), dtype=np.int32)
    anchors_per_target = np.zeros(len(target_ids), dtype=np.int32)

    for cell in np.unique(target_labels):
        target_mask = target_labels == cell
        target_positions = np.flatnonzero(target_mask)
        cell_anchor_ids = anchor_ids[anchor_labels == cell]
        anchors_per_target[target_positions] = len(cell_anchor_ids)
        if len(cell_anchor_ids) == 0:
            continue
        anchor_matrix = residual[cell_anchor_ids].astype(np.float64)
        _, singular_values, right = np.linalg.svd(
            anchor_matrix, full_matrices=False
        )
        if singular_values.size == 0 or singular_values[0] == 0.0:
            continue
        rank = int(
            np.count_nonzero(singular_values > singular_values[0] * rank_rtol)
        )
        ranks[target_positions] = rank
        row_basis = right[:rank]
        targets = residual[target_ids[target_positions]].astype(np.float64)
        predictions[target_positions] = (targets @ row_basis.T) @ row_basis

    truth = residual[target_ids].astype(np.float64)
    truth_norm = np.linalg.norm(truth, axis=1)
    prediction_norm = np.linalg.norm(predictions, axis=1)
    cosine = np.divide(
        np.sum(predictions * truth, axis=1),
        prediction_norm * truth_norm,
        out=np.zeros(len(target_ids), dtype=np.float64),
        where=(prediction_norm > 0.0) & (truth_norm > 0.0),
    )

    gallery = residual[gallery_ids].astype(np.float64)
    gallery_norm = np.linalg.norm(gallery, axis=1, keepdims=True)
    gallery = np.divide(
        gallery,
        gallery_norm,
        out=np.zeros_like(gallery),
        where=gallery_norm > 0.0,
    )
    unit_prediction = np.divide(
        predictions,
        prediction_norm[:, None],
        out=np.zeros_like(predictions),
        where=prediction_norm[:, None] > 0.0,
    )
    scores = unit_prediction @ gallery.T
    predicted = np.argmax(scores, axis=1)
    # gallery_ids begins with target_ids in the same order.
    valid = prediction_norm > 0.0
    r1 = np.mean(valid & (predicted == np.arange(len(target_ids))))
    return {
        "target_count": int(len(target_ids)),
        "mean_anchors_in_target_cell": float(anchors_per_target.mean()),
        "median_anchors_in_target_cell": float(np.median(anchors_per_target)),
        "target_cell_anchor_coverage": float(np.mean(anchors_per_target > 0)),
        "mean_identified_span_rank": float(ranks.mean()),
        "full_residual_rank_fraction": float(np.mean(ranks >= residual.shape[1])),
        "target_cosine_mean": float(cosine.mean()),
        "target_cosine_median": float(np.median(cosine)),
        "residual_gallery_r1": float(r1),
    }


def select_attack_sets(
    n: int,
    targets: int,
    gallery: int,
    maximum_anchors: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    required = targets + max(0, gallery - targets) + maximum_anchors
    if required > n:
        raise ValueError(
            f"attack disjoint sets require {required} rows but pool has {n}"
        )
    order = np.random.default_rng(seed).permutation(n)
    target_ids = order[:targets]
    distractor_count = gallery - targets
    distractors = order[targets : targets + distractor_count]
    gallery_ids = np.concatenate([target_ids, distractors])
    anchor_start = targets + distractor_count
    anchor_ids = order[anchor_start : anchor_start + maximum_anchors]
    return target_ids, gallery_ids, anchor_ids


def load_encoder(
    data_root: Path,
    encoder: str,
    n_pool: int,
    n_queries: int,
    seed: int,
    hash_inputs: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    if encoder not in ENCODERS:
        raise KeyError(f"unknown encoder: {encoder}")
    document_path = data_root / ENCODERS[encoder][0]
    query_path = data_root / ENCODERS[encoder][1]
    manifest = {
        "documents": file_manifest(document_path, hash_inputs),
        "queries": file_manifest(query_path, hash_inputs),
    }
    document_store = np.load(document_path, mmap_mode="r")
    query_store = np.load(query_path, mmap_mode="r")
    if document_store.ndim != 2 or query_store.ndim != 2:
        raise ValueError("embedding stores must be matrices")
    if document_store.shape[1] != query_store.shape[1]:
        raise ValueError("document/query embedding dimensions differ")
    documents, queries, positives, pool_ids = choose_pool(
        document_store, query_store, n_pool, n_queries, seed
    )
    manifest["selected_pool_global_ids_sha256"] = hashlib.sha256(
        np.ascontiguousarray(pool_ids).view(np.uint8)
    ).hexdigest()
    manifest["selected_pool_rows"] = int(len(pool_ids))
    return documents, queries, positives, manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--encoders", type=parse_csv, default=["e5-small"])
    parser.add_argument(
        "--prefix-designs",
        type=parse_csv,
        default=["pca", "task_ordered", "random"],
    )
    parser.add_argument(
        "--partition-rules",
        type=parse_csv,
        default=["kmeans", "balanced_kmeans", "random_balanced"],
    )
    parser.add_argument(
        "--dpub-fractions", type=parse_float_csv, default=[0.125, 0.25, 0.5]
    )
    parser.add_argument("--cells", type=parse_int_csv, default=[16, 64, 256])
    parser.add_argument(
        "--candidate-counts", type=parse_int_csv, default=[100, 200]
    )
    parser.add_argument(
        "--anchor-budgets",
        type=parse_int_csv,
        default=[32, 128, 512, 2048, 8192],
    )
    parser.add_argument("--pool", type=int, default=50_000)
    parser.add_argument("--queries", type=int, default=500)
    parser.add_argument("--calibration-fraction", type=float, default=0.4)
    parser.add_argument("--task-negatives", type=int, default=16)
    parser.add_argument("--pca-fit", type=int, default=50_000)
    parser.add_argument("--pca-chunk", type=int, default=4096)
    parser.add_argument("--query-batch", type=int, default=16)
    parser.add_argument("--leakage-probes", type=int, default=128)
    parser.add_argument("--target-count", type=int, default=64)
    parser.add_argument("--gallery-size", type=int, default=1000)
    parser.add_argument("--neighbour-k", type=int, default=10)
    parser.add_argument("--kmeans-batch", type=int, default=2048)
    parser.add_argument("--kmeans-max-iter", type=int, default=30)
    parser.add_argument("--rank-rtol", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=20260730)
    parser.add_argument("--hash-inputs", action="store_true")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    allowed_prefix = {"pca", "task_ordered", "random"}
    allowed_partition = {"kmeans", "balanced_kmeans", "random_balanced"}
    if set(args.prefix_designs) - allowed_prefix:
        raise ValueError(
            f"unknown prefix designs: {sorted(set(args.prefix_designs)-allowed_prefix)}"
        )
    if set(args.partition_rules) - allowed_partition:
        raise ValueError(
            "unknown partition rules: "
            f"{sorted(set(args.partition_rules)-allowed_partition)}"
        )
    if not args.encoders or not args.prefix_designs or not args.partition_rules:
        raise ValueError("encoder/design/partition grids must be non-empty")
    if not args.dpub_fractions or any(
        not 0.0 < value < 1.0 for value in args.dpub_fractions
    ):
        raise ValueError("dpub fractions must lie in (0,1)")
    integer_grids: Iterable[list[int]] = (
        args.cells,
        args.candidate_counts,
        args.anchor_budgets,
    )
    if any(not grid or min(grid) <= 0 for grid in integer_grids):
        raise ValueError("cells/candidates/anchor grids must contain positive values")
    if args.gallery_size < args.target_count:
        raise ValueError("gallery_size must be at least target_count")


def main() -> int:
    args = parse_args()
    if args.smoke:
        args.encoders = ["e5-small"]
        args.pool = 1500
        args.queries = 64
        args.dpub_fractions = [0.25]
        args.cells = [8]
        args.candidate_counts = [50]
        args.anchor_budgets = [8, 32]
        args.pca_fit = 1200
        args.leakage_probes = 16
        args.target_count = 8
        args.gallery_size = 64
        args.kmeans_batch = 256
        args.kmeans_max_iter = 3
        args.query_batch = 8
        args.hash_inputs = False
    validate_args(args)

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "config.json").exists() and not args.force:
        raise SystemExit(f"output exists: {out}; pass --force to replace generated files")
    if args.force and (out / "run.log").exists():
        (out / "run.log").unlink()
    log = Logger(out / "run.log")
    started = time.perf_counter()

    config = {
        "schema_version": 1,
        "experiment": "exp31_design_ablation",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "command": [sys.executable, *sys.argv],
        "parameters": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "held_out_protocol": (
            "task ordering fitted only on calibration queries; all utility "
            "metrics use the disjoint evaluation-query split"
        ),
        "alignment_identity": (
            "for orthogonal H, minimum-norm OLS from A H^T to A projects a "
            "target residual onto row-span(A); explicit secret keys are unnecessary"
        ),
        "partition_definitions": {
            "kmeans": "MiniBatchKMeans on the public prefix",
            "balanced_kmeans": (
                "same k-means centroids plus deterministic capacity-constrained "
                "nearest-centroid reassignment"
            ),
            "random_balanced": "seeded random assignment with sizes differing by <=1",
        },
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "sklearn": __import__("sklearn").__version__,
        "git_revision": git_revision(),
    }
    atomic_json(out / "config.json", config)
    log(f"START out={out}")

    utility_rows: list[dict[str, Any]] = []
    partition_rows: list[dict[str, Any]] = []
    alignment_rows: list[dict[str, Any]] = []
    manifests: dict[str, Any] = {}
    per_query_arrays: dict[str, np.ndarray] = {}
    design_diagnostics: list[dict[str, Any]] = []

    for encoder_index, encoder in enumerate(args.encoders):
        log(f"ENCODER {encoder}")
        documents, queries, positives, manifest = load_encoder(
            args.data_root.resolve(),
            encoder,
            args.pool,
            args.queries,
            stable_seed(args.seed, encoder, "pool"),
            args.hash_inputs,
        )
        manifests[encoder] = manifest
        n, dimension = documents.shape
        calibration_indices, eval_indices = split_query_indices(
            len(queries),
            args.calibration_fraction,
            stable_seed(args.seed, encoder, "query_split"),
        )
        mean, pca_basis, pca_diagnostics = fit_pca(
            documents,
            args.pca_fit,
            stable_seed(args.seed, encoder, "pca"),
            args.pca_chunk,
            log,
        )
        pca_documents = (documents - mean) @ pca_basis
        pca_queries = queries @ pca_basis
        task_order, task_scores = task_axis_order(
            pca_queries,
            pca_documents,
            positives,
            calibration_indices,
            args.task_negatives,
            stable_seed(args.seed, encoder, "task_order"),
        )
        basis_by_design = {
            "pca": pca_basis,
            "task_ordered": pca_basis[:, task_order],
            "random": random_orthogonal(
                dimension, stable_seed(args.seed, encoder, "random_basis")
            ),
        }
        design_diagnostics.extend(
            [
                {
                    "encoder": encoder,
                    "prefix_design": "pca",
                    "basis_orthogonality_max_abs": float(
                        np.max(
                            np.abs(
                                pca_basis.T @ pca_basis
                                - np.eye(dimension, dtype=np.float32)
                            )
                        )
                    ),
                    "pca": pca_diagnostics,
                },
                {
                    "encoder": encoder,
                    "prefix_design": "task_ordered",
                    "axis_order_sha256": hashlib.sha256(
                        np.ascontiguousarray(task_order).view(np.uint8)
                    ).hexdigest(),
                    "axis_score_max": float(np.max(task_scores)),
                    "axis_score_min": float(np.min(task_scores)),
                },
            ]
        )

        attack_targets, attack_gallery, attack_anchor_order = select_attack_sets(
            n,
            args.target_count,
            args.gallery_size,
            max(args.anchor_budgets),
            stable_seed(args.seed, encoder, "attack_sets"),
        )
        probe_ids = np.random.default_rng(
            stable_seed(args.seed, encoder, "leakage_probes")
        ).choice(n, size=min(args.leakage_probes, n), replace=False)
        true_neighbours = top_neighbours(
            documents, probe_ids, args.neighbour_k, chunk=32
        )

        for prefix_design in args.prefix_designs:
            log(f"  PREFIX {prefix_design}")
            basis = basis_by_design[prefix_design]
            if prefix_design == "pca":
                coordinates = pca_documents
            elif prefix_design == "task_ordered":
                coordinates = pca_documents[:, task_order]
            else:
                coordinates = (documents - mean) @ basis
            if not np.all(np.isfinite(coordinates)):
                raise ValueError(f"non-finite coordinates for {encoder}/{prefix_design}")

            for dpub_fraction in args.dpub_fractions:
                d_pub = max(
                    1,
                    min(dimension - 1, int(round(dimension * dpub_fraction))),
                )
                log(f"    d_pub={d_pub}")
                prefix = np.ascontiguousarray(coordinates[:, :d_pub])
                residual = np.ascontiguousarray(coordinates[:, d_pub:])

                utility, candidates, per_query = evaluate_prefix_utility(
                    documents,
                    queries,
                    positives,
                    eval_indices,
                    mean,
                    basis,
                    coordinates,
                    d_pub,
                    args.candidate_counts,
                    args.query_batch,
                    log,
                )
                public_neighbours = top_neighbours(
                    prefix, probe_ids, args.neighbour_k, chunk=32
                )
                public_overlap = neighbour_overlap(
                    true_neighbours, public_neighbours
                )
                for row in utility:
                    row.update(
                        {
                            "encoder": encoder,
                            "prefix_design": prefix_design,
                            "d_pub": int(d_pub),
                            "d_priv": int(dimension - d_pub),
                            "public_nn_overlap10_mean": float(
                                public_overlap.mean()
                            ),
                            "public_nn_overlap10_p95": float(
                                np.quantile(public_overlap, 0.95)
                            ),
                        }
                    )
                    utility_rows.append(row)
                array_prefix = f"{encoder}__{prefix_design}__dpub{d_pub}"
                for key, value in per_query.items():
                    per_query_arrays[f"{array_prefix}__{key}"] = value

                for cells in args.cells:
                    log(f"      C={cells}: fitting k-means")
                    vanilla, centroids, kmeans_seconds = fit_kmeans_labels(
                        prefix,
                        cells,
                        stable_seed(
                            args.seed, encoder, prefix_design, d_pub, cells, "kmeans"
                        ),
                        args.kmeans_batch,
                        args.kmeans_max_iter,
                    )
                    labels_by_rule: dict[str, tuple[np.ndarray, float]] = {
                        "kmeans": (vanilla, kmeans_seconds)
                    }
                    if "balanced_kmeans" in args.partition_rules:
                        balanced, balance_seconds = capacity_balanced_labels(
                            prefix, centroids, vanilla
                        )
                        labels_by_rule["balanced_kmeans"] = (
                            balanced,
                            kmeans_seconds + balance_seconds,
                        )
                    if "random_balanced" in args.partition_rules:
                        labels_by_rule["random_balanced"] = (
                            random_balanced_labels(
                                n,
                                cells,
                                stable_seed(
                                    args.seed,
                                    encoder,
                                    prefix_design,
                                    d_pub,
                                    cells,
                                    "random_partition",
                                ),
                            ),
                            0.0,
                        )

                    for rule in args.partition_rules:
                        if rule not in labels_by_rule:
                            raise KeyError(f"partition rule was not constructed: {rule}")
                        labels, fit_seconds = labels_by_rule[rule]
                        diagnostics = partition_diagnostics(labels, cells)
                        same_cell = np.asarray(
                            [
                                np.mean(labels[neighbours] == labels[int(probe)])
                                for probe, neighbours in zip(
                                    probe_ids, true_neighbours
                                )
                            ],
                            dtype=np.float64,
                        )
                        for candidate_count, candidate_ids in sorted(candidates.items()):
                            active = np.asarray(
                                [
                                    len(np.unique(labels[row]))
                                    for row in candidate_ids
                                ],
                                dtype=np.float64,
                            )
                            partition_rows.append(
                                {
                                    "encoder": encoder,
                                    "prefix_design": prefix_design,
                                    "d_pub": int(d_pub),
                                    "d_priv": int(dimension - d_pub),
                                    "cells": int(cells),
                                    "partition_rule": rule,
                                    "candidate_count": int(candidate_count),
                                    **diagnostics,
                                    "partition_fit_seconds": float(fit_seconds),
                                    "active_cells_mean": float(active.mean()),
                                    "active_cells_p95": float(
                                        np.quantile(active, 0.95)
                                    ),
                                    "same_cell_true_nn10_mean": float(
                                        same_cell.mean()
                                    ),
                                    "same_cell_true_nn10_p95": float(
                                        np.quantile(same_cell, 0.95)
                                    ),
                                }
                            )

                        for anchor_budget in args.anchor_budgets:
                            attack = span_projection_attack(
                                residual,
                                labels,
                                attack_anchor_order[:anchor_budget],
                                attack_targets,
                                attack_gallery,
                                args.rank_rtol,
                            )
                            alignment_rows.append(
                                {
                                    "encoder": encoder,
                                    "prefix_design": prefix_design,
                                    "d_pub": int(d_pub),
                                    "d_priv": int(dimension - d_pub),
                                    "cells": int(cells),
                                    "partition_rule": rule,
                                    "global_anchor_budget": int(anchor_budget),
                                    **attack,
                                }
                            )
                        log(
                            f"        {rule}: cv={diagnostics['cell_size_cv']:.3f} "
                            f"same-cell-NN={same_cell.mean():.3f}"
                        )

            del coordinates

        log(f"DONE {encoder}")
        del documents, queries, pca_documents

    np.savez_compressed(out / "per_query_utility.npz", **per_query_arrays)
    atomic_json(out / "utility_summary.json", utility_rows)
    write_csv(out / "utility_summary.csv", utility_rows)
    atomic_json(out / "partition_summary.json", partition_rows)
    write_csv(out / "partition_summary.csv", partition_rows)
    atomic_json(out / "alignment_summary.json", alignment_rows)
    write_csv(out / "alignment_summary.csv", alignment_rows)
    atomic_json(out / "input_manifest.json", manifests)
    atomic_json(out / "design_diagnostics.json", design_diagnostics)

    elapsed = time.perf_counter() - started
    run_info = {
        "completed_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "elapsed_seconds": elapsed,
        "utility_rows": len(utility_rows),
        "partition_rows": len(partition_rows),
        "alignment_rows": len(alignment_rows),
        "per_query_arrays": len(per_query_arrays),
        "smoke": args.smoke,
    }
    atomic_json(out / "run_info.json", run_info)
    (out / "README.md").write_text(
        "\n".join(
            [
                "# Experiment 31: SHARD design ablation",
                "",
                "This experiment crosses public-prefix designs with partition rules.",
                "Task ordering uses only a disjoint calibration-query split. Exact",
                "full-space reranking is unchanged; prefix choice affects routing and",
                "public leakage, while partition choice affects compartmentalisation",
                "and the number of active cell keys.",
                "",
                "The minimum-norm OLS result is evaluated as projection onto the",
                "same-cell anchor span. This is algebraically identical for every",
                "orthogonal secret cell key, so no particular key draw is favoured.",
                "",
                "Outputs:",
                "",
                "- `utility_summary.json/csv` and `per_query_utility.npz`;",
                "- `partition_summary.json/csv`;",
                "- `alignment_summary.json/csv`;",
                "- `design_diagnostics.json` and `input_manifest.json`;",
                "- `config.json`, `run_info.json`, and `run.log`.",
                "",
                f"Completed in {elapsed:.1f} seconds.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    log(
        f"FINISH utility={len(utility_rows)} partition={len(partition_rows)} "
        f"alignment={len(alignment_rows)} elapsed={elapsed:.1f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
