"""Experiment 32: formal paired non-inferiority audit for SHARD utility.

This is a standalone additional experiment.  It deliberately does not
reuse aggregate values from the manuscript: per-query raw and SHARD metrics
are recomputed from the frozen BEIR/MIRACL embedding caches.  The primary
one-sided hypotheses are

    H0: E[SHARD - raw] <= -margin
    H1: E[SHARD - raw] >  -margin

for nDCG@10 and Recall@100.  The default absolute margins (0.01 and 0.02)
are the utility tolerances already frozen by Experiment 27.  Paired
query-bootstrap p-values are adjusted jointly with Holm's procedure.

The script imports only numerical helpers from Experiment 23 and does not
modify any existing experiment or manuscript file.

Full cached run (PowerShell):

    python shard/exp32_noninferiority.py `
      --beir-cache /path/to/beir/cache `
      --miracl-cache /path/to/miracl/cache `
      --candidate-counts 200,400 --bootstrap 10000 --hash-inputs

Fast end-to-end smoke run:

    python shard/exp32_noninferiority.py `
      --beir-cache /path/to/beir/cache --smoke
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


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import exp23_corrected_score as E23  # noqa: E402


DEFAULT_OUT = ROOT / "results" / "exp32_noninferiority"
DEFAULT_BEIR_CACHE = ROOT / "results" / "exp17_outputs" / "emb"
DEFAULT_MIRACL_CACHE = ROOT / "results" / "exp17b_outputs" / "emb"
METRICS = ("ndcg10", "recall100")


def parse_csv(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def parse_int_csv(value: str) -> list[int]:
    return [int(part) for part in parse_csv(value)]


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    os.replace(temporary, path)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write an empty table: {path}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def sha256_file(path: Path, block_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def file_record(path: Path, hash_input: bool) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"required cache file is missing: {path}")
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
        "sha256": sha256_file(path) if hash_input else None,
    }


def stable_seed(base: int, *parts: object) -> int:
    payload = "|".join(map(str, (base, *parts))).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2**32)


class Logger:
    def __init__(self, path: Path):
        self.path = path

    def __call__(self, message: str) -> None:
        stamp = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        line = f"{stamp} {message}"
        print(line, flush=True)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")


def load_case(
    suite: str,
    encoder: str,
    dataset: str,
    beir_cache: Path,
    miracl_cache: Path,
    max_queries: int,
    hash_inputs: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    cache = beir_cache if suite == "beir" else miracl_cache
    npz_path = cache / f"{encoder}_{dataset}.npz"
    meta_path = cache / f"{encoder}_{dataset}_meta.json"
    provenance = {
        "embeddings": file_record(npz_path, hash_inputs),
        "metadata": file_record(meta_path, hash_inputs),
    }
    with np.load(npz_path, allow_pickle=False) as stored:
        required = {"D", "Q"}
        missing = required - set(stored.files)
        if missing:
            raise KeyError(f"{npz_path} is missing arrays: {sorted(missing)}")
        documents = np.asarray(stored["D"], dtype=np.float32)
        queries = np.asarray(stored["Q"], dtype=np.float32)
    with meta_path.open("r", encoding="utf-8") as stream:
        metadata = json.load(stream)

    for key in ("qids", "cids", "qrels"):
        if key not in metadata:
            raise KeyError(f"{meta_path} is missing key: {key}")
    query_ids = [str(value) for value in metadata["qids"]]
    if max_queries > 0:
        queries = queries[:max_queries]
        query_ids = query_ids[:max_queries]
    if len(query_ids) != len(queries):
        raise ValueError(
            f"query metadata/array length mismatch: {len(query_ids)} != {len(queries)}"
        )

    corpus_ids = [str(value) for value in metadata["cids"]]
    if len(corpus_ids) != len(documents):
        raise ValueError(
            f"document metadata/array length mismatch: {len(corpus_ids)} "
            f"!= {len(documents)}"
        )
    corpus_index = {doc_id: index for index, doc_id in enumerate(corpus_ids)}
    qrels = metadata["qrels"]
    relevant: list[dict[int, int]] = []
    for query_id in query_ids:
        if query_id not in qrels:
            raise KeyError(f"qrels are missing query id: {query_id}")
        judged = {
            corpus_index[str(doc_id)]: int(relevance)
            for doc_id, relevance in qrels[query_id].items()
            if int(relevance) > 0 and str(doc_id) in corpus_index
        }
        relevant.append(judged)

    return {
        "D": documents,
        "Q": queries,
        "qids": query_ids,
        "relevant": relevant,
    }, provenance


def evaluate_case(
    case: dict[str, Any],
    candidate_counts: list[int],
    dpub_fraction: float,
    routing: str,
    max_pca_docs: int,
    pca_chunk: int,
    transform_chunk: int,
    query_batch: int,
    seed: int,
    log: Logger,
) -> tuple[dict[int, dict[str, np.ndarray]], dict[str, Any]]:
    documents = case["D"]
    queries = case["Q"]
    n_documents, dimension = documents.shape
    if queries.shape[1] != dimension:
        raise ValueError("query and document dimensions differ")
    if not 0.0 < dpub_fraction < 1.0:
        raise ValueError("dpub_fraction must lie strictly between zero and one")
    if not candidate_counts or min(candidate_counts) <= 0:
        raise ValueError("candidate_counts must contain positive integers")

    mean = documents.mean(axis=0, dtype=np.float64).astype(np.float32)
    basis, basis64, _, pca_info = E23.fit_pca(
        documents,
        mean,
        max_pca_docs,
        seed,
        pca_chunk,
        log,
    )
    transformed_documents = E23.transform_documents(
        documents, mean, basis, transform_chunk, log
    )
    scoring_queries = queries @ basis
    if routing == "centered":
        routing_queries = (queries - mean) @ basis
    elif routing == "uncentered":
        routing_queries = scoring_queries
    else:
        raise ValueError(f"unknown routing convention: {routing}")

    d_pub = max(1, min(dimension - 1, int(round(dimension * dpub_fraction))))
    max_candidates = min(max(candidate_counts), n_documents)
    effective_counts = sorted({min(value, n_documents) for value in candidate_counts})
    output: dict[int, dict[str, list[float]]] = {
        count: {
            "raw_ndcg10": [],
            "raw_recall100": [],
            "shard_ndcg10": [],
            "shard_recall100": [],
        }
        for count in effective_counts
    }

    for start in range(0, len(queries), query_batch):
        stop = min(len(queries), start + query_batch)
        raw_batch = queries[start:stop] @ documents.T
        corrected_batch = scoring_queries[start:stop] @ transformed_documents.T
        route_batch = (
            routing_queries[start:stop, :d_pub]
            @ transformed_documents[:, :d_pub].T
        )
        for local, query_index in enumerate(range(start, stop)):
            raw_order = E23.topk(raw_batch[local], 100)
            raw_metric = E23.ranking_metrics(
                raw_order, case["relevant"][query_index]
            )
            candidate_order = E23.topk(route_batch[local], max_candidates)
            for count in effective_counts:
                candidates = candidate_order[:count]
                reranked = candidates[
                    E23.topk(corrected_batch[local, candidates], min(100, count))
                ]
                shard_metric = E23.ranking_metrics(
                    reranked, case["relevant"][query_index]
                )
                output[count]["raw_ndcg10"].append(raw_metric[0])
                output[count]["raw_recall100"].append(raw_metric[2])
                output[count]["shard_ndcg10"].append(shard_metric[0])
                output[count]["shard_recall100"].append(shard_metric[2])
        log(f"  evaluated queries {start + 1}-{stop}/{len(queries)}")

    arrays: dict[int, dict[str, np.ndarray]] = {
        count: {
            key: np.asarray(values, dtype=np.float64)
            for key, values in metrics.items()
        }
        for count, metrics in output.items()
    }
    numeric = {
        "documents": int(n_documents),
        "queries": int(len(queries)),
        "dimension": int(dimension),
        "d_pub": int(d_pub),
        "candidate_counts": effective_counts,
        "pca": pca_info,
        "basis_float64_orthogonality_max_abs": float(
            np.max(np.abs(basis64.T @ basis64 - np.eye(dimension)))
        ),
    }
    return arrays, numeric


def bootstrap_noninferiority(
    difference: np.ndarray,
    margin: float,
    samples: int,
    seed: int,
    alpha: float,
) -> dict[str, float]:
    difference = np.asarray(difference, dtype=np.float64)
    if difference.ndim != 1 or difference.size == 0:
        raise ValueError("paired difference must be a non-empty vector")
    if not np.all(np.isfinite(difference)):
        raise ValueError("paired difference contains non-finite values")
    if margin <= 0.0 or samples <= 0 or not 0.0 < alpha < 0.5:
        raise ValueError("invalid margin/bootstrap/alpha")

    observed = float(difference.mean())
    rng = np.random.default_rng(seed)
    bootstrap_means = np.empty(samples, dtype=np.float64)
    null_means = np.empty(samples, dtype=np.float64)
    null_difference = difference - observed - margin
    block = 512
    for start in range(0, samples, block):
        stop = min(samples, start + block)
        draw = rng.integers(
            0, difference.size, size=(stop - start, difference.size)
        )
        bootstrap_means[start:stop] = difference[draw].mean(axis=1)
        null_means[start:stop] = null_difference[draw].mean(axis=1)

    p_value = (1.0 + float(np.count_nonzero(null_means >= observed))) / (
        samples + 1.0
    )
    return {
        "n_pairs": int(difference.size),
        "mean_difference": observed,
        "margin": float(margin),
        "null_boundary": float(-margin),
        "one_sided_ci95_low": float(np.quantile(bootstrap_means, alpha)),
        "bootstrap_p_value": p_value,
    }


def macro_noninferiority(
    differences: list[np.ndarray],
    margin: float,
    samples: int,
    seed: int,
    alpha: float,
) -> dict[str, float]:
    if not differences:
        raise ValueError("macro analysis requires at least one case")
    observed_by_case = np.asarray(
        [float(np.mean(values)) for values in differences], dtype=np.float64
    )
    observed = float(observed_by_case.mean())
    rng = np.random.default_rng(seed)
    alternative = np.zeros(samples, dtype=np.float64)
    null = np.zeros(samples, dtype=np.float64)
    for values in differences:
        values = np.asarray(values, dtype=np.float64)
        centered_null = values - float(values.mean()) - margin
        block = 512
        for start in range(0, samples, block):
            stop = min(samples, start + block)
            draw = rng.integers(0, len(values), size=(stop - start, len(values)))
            alternative[start:stop] += values[draw].mean(axis=1)
            null[start:stop] += centered_null[draw].mean(axis=1)
    alternative /= len(differences)
    null /= len(differences)
    p_value = (1.0 + float(np.count_nonzero(null >= observed))) / (samples + 1.0)
    return {
        "cases": int(len(differences)),
        "queries_total": int(sum(map(len, differences))),
        "equal_case_macro_mean_difference": observed,
        "margin": float(margin),
        "null_boundary": float(-margin),
        "one_sided_ci95_low": float(np.quantile(alternative, alpha)),
        "bootstrap_p_value": p_value,
    }


def holm_adjust(rows: list[dict[str, Any]], alpha: float) -> None:
    if not rows:
        return
    order = sorted(range(len(rows)), key=lambda index: rows[index]["bootstrap_p_value"])
    running = 0.0
    total = len(rows)
    for rank, index in enumerate(order):
        adjusted = min(1.0, (total - rank) * rows[index]["bootstrap_p_value"])
        running = max(running, adjusted)
        rows[index]["holm_adjusted_p"] = running
        rows[index]["noninferior_holm_fwer"] = bool(running < alpha)
        rows[index]["noninferior_ci_unadjusted"] = bool(
            rows[index]["one_sided_ci95_low"] > rows[index]["null_boundary"]
        )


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


def build_cases(args: argparse.Namespace) -> list[tuple[str, str, str]]:
    cases: list[tuple[str, str, str]] = []
    if args.suite in ("all", "beir"):
        cases.extend(
            ("beir", encoder, dataset)
            for encoder in args.encoders
            for dataset in args.datasets
        )
    if args.suite in ("all", "miracl"):
        cases.extend(
            ("miracl", encoder, language)
            for encoder in args.encoders
            for language in args.languages
        )
    if not cases:
        raise ValueError("no evaluation cases were selected")
    return cases


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("all", "beir", "miracl"), default="all")
    parser.add_argument(
        "--encoders", type=parse_csv, default=list(E23.DEFAULT_ENCODERS)
    )
    parser.add_argument(
        "--datasets", type=parse_csv, default=list(E23.DEFAULT_BEIR)
    )
    parser.add_argument(
        "--languages", type=parse_csv, default=list(E23.DEFAULT_MIRACL)
    )
    parser.add_argument("--beir-cache", type=Path, default=DEFAULT_BEIR_CACHE)
    parser.add_argument("--miracl-cache", type=Path, default=DEFAULT_MIRACL_CACHE)
    parser.add_argument("--candidate-counts", type=parse_int_csv, default=[200, 400])
    parser.add_argument("--dpub-fraction", type=float, default=0.25)
    parser.add_argument(
        "--routing", choices=("centered", "uncentered"), default="centered"
    )
    parser.add_argument("--ndcg-margin", type=float, default=0.01)
    parser.add_argument("--recall100-margin", type=float, default=0.02)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260730)
    parser.add_argument("--max-pca-docs", type=int, default=200_000)
    parser.add_argument("--max-queries", type=int, default=0)
    parser.add_argument("--pca-chunk", type=int, default=4096)
    parser.add_argument("--transform-chunk", type=int, default=32768)
    parser.add_argument("--query-batch", type=int, default=8)
    parser.add_argument("--hash-inputs", action="store_true")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.smoke:
        args.suite = "beir"
        args.encoders = ["multilingual-e5-small"]
        args.datasets = ["scifact"]
        args.candidate_counts = [100]
        args.bootstrap = min(args.bootstrap, 199)
        args.max_pca_docs = min(args.max_pca_docs, 2000)
        args.max_queries = 32
        args.query_batch = min(args.query_batch, 8)
        args.hash_inputs = False

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "config.json").exists() and not args.force:
        raise SystemExit(f"output exists: {out}; pass --force to replace generated files")
    for generated in ("run.log",):
        path = out / generated
        if path.exists() and args.force:
            path.unlink()
    log = Logger(out / "run.log")
    started = time.perf_counter()
    cases = build_cases(args)
    margins = {
        "ndcg10": float(args.ndcg_margin),
        "recall100": float(args.recall100_margin),
    }
    if any(value <= 0.0 for value in margins.values()):
        raise ValueError("non-inferiority margins must be positive")

    config = {
        "schema_version": 1,
        "experiment": "exp32_noninferiority",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "command": [sys.executable, *sys.argv],
        "cases": [
            {"suite": suite, "encoder": encoder, "dataset": dataset}
            for suite, encoder, dataset in cases
        ],
        "candidate_counts": args.candidate_counts,
        "dpub_fraction": args.dpub_fraction,
        "routing": args.routing,
        "metrics": list(METRICS),
        "margins": margins,
        "margin_provenance": (
            "frozen utility tolerances from Experiment 27; not fitted to "
            "Experiment 32 outcomes"
        ),
        "hypothesis": "H0: mean(SHARD-raw) <= -margin; H1: greater",
        "inference": (
            "paired query bootstrap, one-sided alpha; boundary-null bootstrap; "
            "Holm FWER correction over every case x K x metric hypothesis"
        ),
        "alpha": args.alpha,
        "bootstrap_samples": args.bootstrap,
        "bootstrap_seed": args.bootstrap_seed,
        "max_pca_docs": args.max_pca_docs,
        "max_queries": args.max_queries,
        "hash_inputs": args.hash_inputs,
        "smoke": args.smoke,
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "git_revision": git_revision(),
    }
    atomic_json(out / "config.json", config)
    log(f"START cases={len(cases)} out={out}")

    hypotheses: list[dict[str, Any]] = []
    per_query: dict[str, np.ndarray] = {}
    macro_groups: dict[tuple[int, str], list[np.ndarray]] = {}
    provenance: dict[str, Any] = {}
    case_summaries: list[dict[str, Any]] = []

    for case_index, (suite, encoder, dataset) in enumerate(cases):
        tag = f"{suite}_{encoder}_{dataset}"
        log(f"CASE {tag}")
        case, input_files = load_case(
            suite,
            encoder,
            dataset,
            args.beir_cache.resolve(),
            args.miracl_cache.resolve(),
            args.max_queries,
            args.hash_inputs,
        )
        provenance[tag] = input_files
        arrays, numeric = evaluate_case(
            case,
            args.candidate_counts,
            args.dpub_fraction,
            args.routing,
            args.max_pca_docs,
            args.pca_chunk,
            args.transform_chunk,
            args.query_batch,
            args.bootstrap_seed + case_index,
            log,
        )
        case_summaries.append({"case": tag, **numeric})

        for candidate_count, metrics in arrays.items():
            for metric in METRICS:
                raw = metrics[f"raw_{metric}"]
                shard = metrics[f"shard_{metric}"]
                difference = shard - raw
                prefix = f"{tag}__kc{candidate_count}__{metric}"
                per_query[f"{prefix}__raw"] = raw.astype(np.float32)
                per_query[f"{prefix}__shard"] = shard.astype(np.float32)
                per_query[f"{prefix}__difference"] = difference.astype(np.float32)
                test = bootstrap_noninferiority(
                    difference,
                    margins[metric],
                    args.bootstrap,
                    stable_seed(
                        args.bootstrap_seed, tag, candidate_count, metric
                    ),
                    args.alpha,
                )
                hypotheses.append(
                    {
                        "scope": "case",
                        "suite": suite,
                        "encoder": encoder,
                        "dataset": dataset,
                        "candidate_count": int(candidate_count),
                        "d_pub": numeric["d_pub"],
                        "routing": args.routing,
                        "metric": metric,
                        "raw_mean": float(raw.mean()),
                        "shard_mean": float(shard.mean()),
                        **test,
                    }
                )
                macro_groups.setdefault((candidate_count, metric), []).append(
                    difference
                )
        log(f"DONE {tag}")

    holm_adjust(hypotheses, args.alpha)
    macro_rows: list[dict[str, Any]] = []
    for (candidate_count, metric), differences in sorted(macro_groups.items()):
        test = macro_noninferiority(
            differences,
            margins[metric],
            args.bootstrap,
            stable_seed(
                args.bootstrap_seed, "equal_case_macro", candidate_count, metric
            ),
            args.alpha,
        )
        macro_rows.append(
            {
                "scope": "equal_case_macro",
                "candidate_count": int(candidate_count),
                "metric": metric,
                **test,
                "noninferior_ci": bool(
                    test["one_sided_ci95_low"] > test["null_boundary"]
                ),
            }
        )

    np.savez_compressed(out / "per_query_metrics.npz", **per_query)
    atomic_json(out / "hypotheses.json", hypotheses)
    write_csv(out / "hypotheses.csv", hypotheses)
    atomic_json(out / "macro_hypotheses.json", macro_rows)
    write_csv(out / "macro_hypotheses.csv", macro_rows)
    atomic_json(out / "case_summaries.json", case_summaries)
    atomic_json(out / "input_manifest.json", provenance)

    elapsed = time.perf_counter() - started
    run_info = {
        "completed_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "elapsed_seconds": elapsed,
        "hypotheses": len(hypotheses),
        "holm_rejections_noninferior": int(
            sum(bool(row["noninferior_holm_fwer"]) for row in hypotheses)
        ),
        "per_query_arrays": len(per_query),
        "smoke": args.smoke,
    }
    atomic_json(out / "run_info.json", run_info)
    (out / "README.md").write_text(
        "\n".join(
            [
                "# Experiment 32: utility non-inferiority",
                "",
                "The experiment recomputes paired per-query raw and SHARD metrics.",
                "The null is `mean(SHARD - raw) <= -margin`. The default margins",
                "(0.01 nDCG@10 and 0.02 Recall@100) were inherited from the",
                "pre-existing Experiment 27 utility-matching protocol.",
                "",
                "Case-level p-values use a boundary-null paired query bootstrap.",
                "Holm adjustment controls family-wise error over all case,",
                "candidate-count and metric hypotheses. Equal-case macro results",
                "are reported separately and do not replace the multiplicity-aware",
                "case results.",
                "",
                f"Completed {len(hypotheses)} hypotheses in {elapsed:.1f} seconds.",
                "",
                "Machine-readable outputs:",
                "",
                "- `hypotheses.json/csv`: case-level tests and Holm decisions;",
                "- `macro_hypotheses.json/csv`: stratified equal-case macro tests;",
                "- `per_query_metrics.npz`: raw, SHARD and paired differences;",
                "- `case_summaries.json`: PCA and geometry diagnostics;",
                "- `input_manifest.json`: cache provenance;",
                "- `config.json` and `run_info.json`: frozen protocol and runtime.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    log(
        f"FINISH hypotheses={len(hypotheses)} "
        f"holm_noninferior={run_info['holm_rejections_noninferior']} "
        f"elapsed={elapsed:.1f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
