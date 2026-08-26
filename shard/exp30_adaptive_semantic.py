"""Experiment 30: adaptive SHARD attack and disjoint-reference semantic leakage.

This experiment closes two deliberately separate questions left open by the
earlier alignment and Vec2Text audits.

1. Can an attacker trained on an *independent* auxiliary corpus do better than
   a cell-local minimum-norm alignment when only a few plaintext pairs from a
   target cell are known?
2. Even when the exact protected text is absent from the attacker's reference
   corpus, does the recovered representation disclose its semantic class or
   retrieve a semantically close document?

The protected collection is the cached AG News test subset used by Experiment
29 (plus the same synthetic records when fitting the public SHARD geometry).
The auxiliary/reference collection is sampled from the official AG News train
split.  Exact normalized-text hashes are removed across the split boundary.
The protected embeddings, full PCA basis, and mean are reused byte-for-byte
from Experiment 29.  Reference embeddings use the same cached GTR-T5-base
checkpoint and are checked against the protected cache before the attack.

The strongest attack in this script is intentionally attacker-favourable.  It
is granted the exact PCA basis and mean and the *native* public prefix, as if
the one global prefix key had already been recovered from a separate global
known-pair budget.  A universal MLP, fitted only to the disjoint AG News train
split, predicts the native residual from that prefix.  In each protected cell,
minimum-norm OLS identifies the anchor span.  ``prior_null_ols`` keeps the
identified span exactly and fills only its unidentified null space with the
universal prediction.  ``adaptive_cv`` additionally lets a held-out subset of
the disclosed in-cell pairs choose between OLS, null-space completion, and a
ridge correction around the universal prior.

Semantic lookup is performed against the disjoint train reference set.  AG
News class recovery is an objective attribute-inference outcome.  Cosine
similarity is also scored by a separately cached all-mpnet-base-v2 model, not
by the GTR model used by the attacker.  Token Jaccard is retained only as a
secondary diagnostic.

Outputs include deterministic configuration/provenance, reference manifests,
per-target observations, clustered descriptive bootstrap intervals, paired
deltas, learned-prior checkpoints, embedding caches, and a run log.

Examples, from the repository root:

    python shard/exp30_adaptive_semantic.py --profile smoke
    python shard/exp30_adaptive_semantic.py --profile full

The full profile is designed for an 8-GiB RTX 5060.  It never trains or
fine-tunes the GTR or MPNet encoders; only the small residual-prior MLPs are
trained.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import html
import importlib.metadata
import json
import logging
import os
import platform
import re
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable


os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import faiss
import numpy as np
import torch
from datasets import Dataset
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent


PROFILES: dict[str, dict[str, Any]] = {
    "smoke": {
        "n_reference": 1_000,
        "n_targets_per_cell": 2,
        "geometries": "192:4:17:101",
        "known_pairs": "8,16",
        "prior_hidden": 128,
        "prior_epochs": 4,
        "prior_batch_size": 256,
        "bootstrap_reps": 100,
        "encode_batch_size": 64,
        "search_k": 5,
    },
    "full": {
        "n_reference": 40_000,
        "n_targets_per_cell": 8,
        "geometries": "192:16:17:101;384:32:29:107",
        "known_pairs": "8,16,32,64",
        "prior_hidden": 512,
        "prior_epochs": 40,
        "prior_batch_size": 512,
        "bootstrap_reps": 2_000,
        "encode_batch_size": 128,
        "search_k": 10,
    },
}

LABEL_NAMES = {
    0: "World",
    1: "Sports",
    2: "Business",
    3: "Sci/Tech",
}

METRICS = (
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


@dataclass(frozen=True)
class Geometry:
    d_pub: int
    cells: int
    cell_seed: int
    key_seed: int

    @property
    def base_id(self) -> str:
        return f"p{self.d_pub}_c{self.cells}_cs{self.cell_seed}"

    @property
    def run_id(self) -> str:
        return f"{self.base_id}_ks{self.key_seed}"


class ResidualPrior(torch.nn.Module):
    """Small universal prefix-to-residual predictor."""

    def __init__(self, d_in: int, d_out: int, hidden: int):
        super().__init__()
        self.network = torch.nn.Sequential(
            torch.nn.Linear(d_in, hidden),
            torch.nn.GELU(),
            torch.nn.Linear(hidden, hidden),
            torch.nn.GELU(),
            torch.nn.Linear(hidden, d_out),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.network(value)


def parse_ints(value: str) -> list[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def parse_floats(value: str) -> list[float]:
    return [float(part.strip()) for part in value.split(",") if part.strip()]


def parse_geometries(value: str) -> list[Geometry]:
    result: list[Geometry] = []
    for item in value.split(";"):
        if not item.strip():
            continue
        fields = [int(part.strip()) for part in item.split(":")]
        if len(fields) != 4:
            raise ValueError(
                f"Geometry {item!r} is not d_pub:cells:cell_seed:key_seed"
            )
        result.append(Geometry(*fields))
    if not result:
        raise ValueError("At least one geometry is required")
    if len({item.run_id for item in result}) != len(result):
        raise ValueError("Geometry run identifiers must be unique")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=sorted(PROFILES), default="full")
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "results" / "exp30_adaptive_semantic",
    )
    parser.add_argument(
        "--exp29-cache",
        type=Path,
        help="Directory containing Experiment 29 corpus, GTR embeddings and PCA.",
    )
    parser.add_argument("--n-reference", type=int)
    parser.add_argument("--n-targets-per-cell", type=int)
    parser.add_argument("--geometries")
    parser.add_argument("--known-pairs")
    parser.add_argument("--prior-hidden", type=int)
    parser.add_argument("--prior-epochs", type=int)
    parser.add_argument("--prior-batch-size", type=int)
    parser.add_argument("--prior-learning-rate", type=float, default=1e-3)
    parser.add_argument("--prior-weight-decay", type=float, default=1e-5)
    parser.add_argument("--prior-patience", type=int, default=6)
    parser.add_argument("--bootstrap-reps", type=int)
    parser.add_argument("--encode-batch-size", type=int)
    parser.add_argument("--search-k", type=int)
    parser.add_argument("--max-gtr-tokens", type=int, default=32)
    parser.add_argument("--max-judge-tokens", type=int, default=128)
    parser.add_argument("--reference-seed", type=int, default=300030)
    parser.add_argument("--selection-seed", type=int, default=300031)
    parser.add_argument("--prior-seed", type=int, default=300032)
    parser.add_argument("--bootstrap-seed", type=int, default=300033)
    parser.add_argument("--kmeans-iters", type=int, default=100)
    parser.add_argument("--rank-rtol", type=float, default=1e-6)
    parser.add_argument(
        "--ridge-grid",
        default="0,1e-6,1e-4,1e-2,1,100",
        help="Relative ridge penalties for the adaptive correction branch.",
    )
    parser.add_argument(
        "--min-gtr-cache-cosine",
        type=float,
        default=0.995,
        help="Abort if attacker-side GTR encoding is incompatible with Exp29.",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args()
    for name, value in PROFILES[args.profile].items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    args.known_pairs_parsed = sorted(set(parse_ints(args.known_pairs)))
    args.geometries_parsed = parse_geometries(args.geometries)
    args.ridge_grid_parsed = sorted(set(parse_floats(args.ridge_grid)))
    if not args.known_pairs_parsed or min(args.known_pairs_parsed) <= 0:
        raise ValueError("known-pairs must contain positive integers")
    if args.search_k <= 0:
        raise ValueError("search-k must be positive")
    return args


def setup_logging(out: Path) -> logging.Logger:
    out.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("exp30")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    file_handler = logging.FileHandler(out / "run.log", mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(stream)
    logger.addHandler(file_handler)
    return logger


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Geometry):
        return asdict(value)
    raise TypeError(f"Cannot serialize {type(value)}")


def dump_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=json_default),
        encoding="utf-8",
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def gpu_snapshot() -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {"available": False}
    free, total = torch.cuda.mem_get_info(0)
    return {
        "available": True,
        "name": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "total_bytes": int(total),
        "free_bytes": int(free),
        "total_gib": total / 2**30,
        "free_gib": free / 2**30,
    }


def normalize_text(value: str) -> str:
    value = html.unescape(str(value)).replace("\\", " ")
    return re.sub(r"\s+", " ", value).strip()


def canonical_tokens(value: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", normalize_text(value).lower())


def canonical_hash(value: str) -> str:
    return text_sha256(" ".join(canonical_tokens(value)))


def token_jaccard(left: str, right: str) -> float:
    a, b = set(canonical_tokens(left)), set(canonical_tokens(right))
    return len(a & b) / len(a | b) if a or b else 1.0


def find_exp29_cache(explicit: Path | None) -> Path:
    candidates = [
        explicit,
        Path(os.environ["EXP29_CACHE"]) if os.environ.get("EXP29_CACHE") else None,
        REPO_ROOT / "results" / "exp29_shard_vec2text",
    ]
    required = ("corpus.jsonl", "embeddings_gtr_base.npy", "full_pca.npz")
    for candidate in candidates:
        if candidate is not None and all((candidate / name).exists() for name in required):
            return candidate.resolve()
    raise FileNotFoundError(
        "Could not find an Experiment 29 cache with " + ", ".join(required)
    )


def find_ag_arrow(split: str) -> Path:
    root = Path.home() / ".cache" / "huggingface" / "datasets" / "ag_news"
    candidates = sorted(root.glob(f"**/ag_news-{split}.arrow"))
    if not candidates:
        raise FileNotFoundError(f"Cached AG News {split} Arrow file not found under {root}")
    return candidates[0].resolve()


def load_protected(
    exp29: Path,
    test_arrow: Path,
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, np.ndarray, dict[int, int]]:
    records = [
        json.loads(line)
        for line in (exp29 / "corpus.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    embeddings = np.load(exp29 / "embeddings_gtr_base.npy").astype(np.float32, copy=False)
    pca = np.load(exp29 / "full_pca.npz")
    mu = pca["mu"].astype(np.float32, copy=False)
    basis = pca["basis"].astype(np.float32, copy=False)
    if embeddings.shape != (len(records), basis.shape[0]):
        raise ValueError("Experiment 29 corpus/embedding/PCA shapes are inconsistent")

    test = Dataset.from_file(str(test_arrow))
    label_by_text: dict[str, int] = {}
    ambiguous: set[str] = set()
    for row in test:
        key = normalize_text(row["text"])
        label = int(row["label"])
        if key in label_by_text and label_by_text[key] != label:
            ambiguous.add(key)
        label_by_text[key] = label
    labels: dict[int, int] = {}
    for index, record in enumerate(records):
        if record["source"] != "ag_news":
            continue
        key = normalize_text(record["original"])
        if key in ambiguous or key not in label_by_text:
            raise ValueError(f"Could not assign an unambiguous AG News label at row {index}")
        labels[index] = label_by_text[key]
    if not labels:
        raise ValueError("No AG News records found in Experiment 29 corpus")
    return records, embeddings, mu, basis, labels


def select_disjoint_reference(
    train_arrow: Path,
    protected_records: list[dict[str, Any]],
    n_reference: int,
    seed: int,
) -> tuple[list[str], np.ndarray, np.ndarray, int, int]:
    protected_hashes = {
        canonical_hash(record["original"])
        for record in protected_records
        if record["source"] == "ag_news"
    }
    train = Dataset.from_file(str(train_arrow))
    by_label: dict[int, list[int]] = defaultdict(list)
    texts_by_index: dict[int, str] = {}
    cross_split_removed = 0
    within_train_removed = 0
    seen_train_hashes: set[str] = set()
    for index, row in enumerate(train):
        text = normalize_text(row["text"])
        if not text:
            continue
        digest = canonical_hash(text)
        if digest in protected_hashes:
            cross_split_removed += 1
            continue
        # Arrow order is stable, so retaining the first occurrence makes the
        # data-integrity repair deterministic before stratified sampling.
        if digest in seen_train_hashes:
            within_train_removed += 1
            continue
        seen_train_hashes.add(digest)
        label = int(row["label"])
        by_label[label].append(index)
        texts_by_index[index] = text
    labels = sorted(by_label)
    if labels != [0, 1, 2, 3]:
        raise ValueError(f"Unexpected AG News labels: {labels}")
    if n_reference > sum(len(by_label[label]) for label in labels):
        raise ValueError("Requested reference set is larger than available disjoint rows")

    rng = np.random.default_rng(seed)
    base, remainder = divmod(n_reference, len(labels))
    selected: list[tuple[int, int]] = []
    for order, label in enumerate(labels):
        count = base + int(order < remainder)
        candidates = np.asarray(by_label[label], dtype=np.int64)
        chosen = rng.choice(candidates, size=count, replace=False)
        selected.extend((int(index), label) for index in chosen)
    rng.shuffle(selected)
    arrow_indices = np.asarray([index for index, _ in selected], dtype=np.int64)
    reference_labels = np.asarray([label for _, label in selected], dtype=np.int64)
    texts = [texts_by_index[int(index)] for index in arrow_indices]
    hashes = [canonical_hash(text) for text in texts]
    if len(set(hashes)) != len(hashes):
        raise ValueError("Reference sample contains exact normalized-text duplicates")
    label_counts = np.bincount(reference_labels, minlength=4)
    if int(label_counts.max() - label_counts.min()) > 1:
        raise RuntimeError(f"Reference class balance regression: {label_counts.tolist()}")
    return (
        texts,
        reference_labels,
        arrow_indices,
        cross_split_removed,
        within_train_removed,
    )


def model_cache_revision(model_name: str) -> str | None:
    encoded = "models--" + model_name.replace("/", "--")
    ref = Path.home() / ".cache" / "huggingface" / "hub" / encoded / "refs" / "main"
    return ref.read_text(encoding="utf-8").strip() if ref.exists() else None


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.divide(
        matrix,
        norm,
        out=np.zeros_like(matrix, dtype=np.float32),
        where=norm > 0,
    ).astype(np.float32, copy=False)


def encode_sentence_transformer(
    model_name: str,
    texts: list[str],
    max_tokens: int,
    batch_size: int,
    normalize: bool,
    logger: logging.Logger,
) -> np.ndarray:
    if not torch.cuda.is_available():
        raise RuntimeError("Experiment 30 requires CUDA for encoder inference")
    logger.info("Loading %s", model_name)
    model = SentenceTransformer(model_name, device="cuda", local_files_only=True)
    model.max_seq_length = max_tokens
    started = time.time()
    values = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=normalize,
    ).astype(np.float32, copy=False)
    logger.info(
        "Encoded %d texts with %s in %.1fs; shape=%s",
        len(texts),
        model_name,
        time.time() - started,
        values.shape,
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return values


def load_or_encode_reference(
    args: argparse.Namespace,
    out: Path,
    texts: list[str],
    labels: np.ndarray,
    arrow_indices: np.ndarray,
    protected_records: list[dict[str, Any]],
    protected_embeddings: np.ndarray,
    protected_labels: dict[int, int],
    logger: logging.Logger,
) -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray], dict[str, Any]]:
    manifest_hash = hashlib.sha256()
    for text, label, index in zip(texts, labels, arrow_indices):
        manifest_hash.update(canonical_hash(text).encode("ascii"))
        manifest_hash.update(f":{int(label)}:{int(index)}\n".encode("ascii"))
    reference_fingerprint = manifest_hash.hexdigest()

    gtr_path = out / "reference_gtr_base.npy"
    judge_path = out / "reference_all_mpnet.npy"
    target_judge_path = out / "protected_ag_all_mpnet.npz"
    meta_path = out / "embedding_cache_metadata.json"

    protected_indices = np.asarray(sorted(protected_labels), dtype=np.int64)
    protected_texts = [protected_records[int(i)]["reference"] for i in protected_indices]

    compatible_cache = False
    meta: dict[str, Any] = {}
    if args.resume and all(path.exists() for path in (gtr_path, judge_path, target_judge_path, meta_path)):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        compatible_cache = (
            meta.get("reference_fingerprint_sha256") == reference_fingerprint
            and meta.get("n_reference") == len(texts)
            and meta.get("max_gtr_tokens") == args.max_gtr_tokens
            and meta.get("max_judge_tokens") == args.max_judge_tokens
        )
    if compatible_cache:
        logger.info("Reusing compatible Experiment 30 embedding caches")
        reference_gtr = np.load(gtr_path).astype(np.float32, copy=False)
        reference_judge = np.load(judge_path).astype(np.float32, copy=False)
        target_cache = np.load(target_judge_path)
        cached_indices = target_cache["indices"].astype(np.int64, copy=False)
        if not np.array_equal(cached_indices, protected_indices):
            raise RuntimeError("Cached protected judge indices do not match corpus")
        target_values = target_cache["embeddings"].astype(np.float32, copy=False)
        target_judge = {
            int(index): target_values[pos] for pos, index in enumerate(cached_indices)
        }
        return reference_gtr, reference_judge, target_judge, meta

    gtr_name = "sentence-transformers/gtr-t5-base"
    # Validate the attacker-side encoder against the exact cached Exp29 path.
    validation_indices = protected_indices[: min(64, len(protected_indices))]
    validation_texts = [protected_records[int(i)]["reference"] for i in validation_indices]
    validation = encode_sentence_transformer(
        gtr_name,
        validation_texts,
        args.max_gtr_tokens,
        args.encode_batch_size,
        False,
        logger,
    )
    exact = protected_embeddings[validation_indices]
    compatibility = np.sum(l2_normalize(validation) * l2_normalize(exact), axis=1)
    if float(compatibility.mean()) < args.min_gtr_cache_cosine:
        raise RuntimeError(
            "Attacker-side GTR embedding path is incompatible with Exp29: "
            f"mean cosine={compatibility.mean():.6f}"
        )
    reference_gtr = encode_sentence_transformer(
        gtr_name,
        texts,
        args.max_gtr_tokens,
        args.encode_batch_size,
        False,
        logger,
    )
    np.save(gtr_path, reference_gtr)

    judge_name = "sentence-transformers/all-mpnet-base-v2"
    reference_judge = encode_sentence_transformer(
        judge_name,
        texts,
        args.max_judge_tokens,
        args.encode_batch_size,
        True,
        logger,
    )
    target_values = encode_sentence_transformer(
        judge_name,
        protected_texts,
        args.max_judge_tokens,
        args.encode_batch_size,
        True,
        logger,
    )
    np.save(judge_path, reference_judge)
    np.savez(target_judge_path, indices=protected_indices, embeddings=target_values)
    target_judge = {
        int(index): target_values[pos] for pos, index in enumerate(protected_indices)
    }
    meta = {
        "reference_fingerprint_sha256": reference_fingerprint,
        "n_reference": len(texts),
        "max_gtr_tokens": args.max_gtr_tokens,
        "max_judge_tokens": args.max_judge_tokens,
        "gtr_model": gtr_name,
        "gtr_revision": model_cache_revision(gtr_name),
        "gtr_embedding_path": "SentenceTransformer.encode, unnormalised",
        "gtr_exp29_compatibility_mean_cosine": float(compatibility.mean()),
        "gtr_exp29_compatibility_min_cosine": float(compatibility.min()),
        "judge_model": judge_name,
        "judge_revision": model_cache_revision(judge_name),
        "judge_embedding_path": "SentenceTransformer.encode, L2-normalised",
        "reference_gtr_shape": list(reference_gtr.shape),
        "reference_judge_shape": list(reference_judge.shape),
        "protected_judge_shape": list(target_values.shape),
    }
    dump_json(meta_path, meta)
    return reference_gtr, reference_judge, target_judge, meta


def train_or_load_prior(
    args: argparse.Namespace,
    geometry: Geometry,
    reference_coordinates: np.ndarray,
    reference_fingerprint: str,
    out: Path,
    logger: logging.Logger,
) -> tuple[ResidualPrior, dict[str, np.ndarray], dict[str, Any]]:
    d_pub = geometry.d_pub
    prefix = reference_coordinates[:, :d_pub].astype(np.float32, copy=False)
    residual = reference_coordinates[:, d_pub:].astype(np.float32, copy=False)
    model_path = out / f"prior_{geometry.base_id}.pt"
    scaler_path = out / f"prior_{geometry.base_id}_scaler.npz"
    meta_path = out / f"prior_{geometry.base_id}_metadata.json"
    fingerprint_payload = {
        "geometry": asdict(geometry),
        "n_reference": len(prefix),
        "reference_fingerprint_sha256": reference_fingerprint,
        "hidden": args.prior_hidden,
        "epochs": args.prior_epochs,
        "batch_size": args.prior_batch_size,
        "learning_rate": args.prior_learning_rate,
        "weight_decay": args.prior_weight_decay,
        "seed": args.prior_seed,
    }
    fingerprint = text_sha256(json.dumps(fingerprint_payload, sort_keys=True))

    device = torch.device("cuda")
    model = ResidualPrior(d_pub, residual.shape[1], args.prior_hidden)
    if args.resume and all(path.exists() for path in (model_path, scaler_path, meta_path)):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("fingerprint_sha256") == fingerprint:
            scalers_npz = np.load(scaler_path)
            scalers = {name: scalers_npz[name] for name in scalers_npz.files}
            model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
            model.to(device).eval()
            logger.info("Reusing universal residual prior %s", geometry.base_id)
            return model, scalers, meta

    rng = np.random.default_rng(args.prior_seed + d_pub)
    order = rng.permutation(len(prefix))
    n_val = max(1, int(round(0.1 * len(order))))
    val_index, train_index = order[:n_val], order[n_val:]
    u_mean = prefix[train_index].mean(axis=0, dtype=np.float64).astype(np.float32)
    u_std = prefix[train_index].std(axis=0, dtype=np.float64).astype(np.float32)
    r_mean = residual[train_index].mean(axis=0, dtype=np.float64).astype(np.float32)
    r_std = residual[train_index].std(axis=0, dtype=np.float64).astype(np.float32)
    u_std = np.maximum(u_std, 1e-6)
    r_std = np.maximum(r_std, 1e-6)
    scalers = {"u_mean": u_mean, "u_std": u_std, "r_mean": r_mean, "r_std": r_std}

    torch.manual_seed(args.prior_seed + d_pub)
    torch.cuda.manual_seed_all(args.prior_seed + d_pub)
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.prior_learning_rate,
        weight_decay=args.prior_weight_decay,
    )
    loss_fn = torch.nn.MSELoss()
    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    patience = 0
    history: list[dict[str, float | int]] = []
    generator = torch.Generator(device="cpu")
    generator.manual_seed(args.prior_seed + d_pub + 1)

    def batches(indices: np.ndarray, shuffle: bool) -> Iterable[np.ndarray]:
        if shuffle:
            permutation = torch.randperm(
                len(indices), generator=generator
            ).numpy()
            indices = indices[permutation]
        for start in range(0, len(indices), args.prior_batch_size):
            yield indices[start : start + args.prior_batch_size]

    started = time.time()
    for epoch in range(args.prior_epochs):
        model.train()
        train_sum = 0.0
        train_n = 0
        for index in batches(train_index, True):
            u = torch.from_numpy((prefix[index] - u_mean) / u_std).to(device)
            r = torch.from_numpy((residual[index] - r_mean) / r_std).to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(u)
            loss = loss_fn(prediction, r)
            loss.backward()
            optimizer.step()
            train_sum += float(loss.detach()) * len(index)
            train_n += len(index)
        model.eval()
        val_sum = 0.0
        val_n = 0
        with torch.no_grad():
            for index in batches(val_index, False):
                u = torch.from_numpy((prefix[index] - u_mean) / u_std).to(device)
                r = torch.from_numpy((residual[index] - r_mean) / r_std).to(device)
                loss = loss_fn(model(u), r)
                val_sum += float(loss) * len(index)
                val_n += len(index)
        train_loss = train_sum / train_n
        val_loss = val_sum / val_n
        history.append(
            {"epoch": epoch + 1, "train_standardized_mse": train_loss,
             "validation_standardized_mse": val_loss}
        )
        logger.info(
            "Prior %s epoch %d/%d: train=%.6f val=%.6f",
            geometry.base_id,
            epoch + 1,
            args.prior_epochs,
            train_loss,
            val_loss,
        )
        if val_loss < best_loss - 1e-6:
            best_loss = val_loss
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= args.prior_patience:
                logger.info("Prior %s early-stopped at epoch %d", geometry.base_id, epoch + 1)
                break
    if best_state is None:
        raise RuntimeError("Universal prior training produced no checkpoint")
    model.load_state_dict(best_state)
    model.to(device).eval()
    torch.save(best_state, model_path)
    np.savez(scaler_path, **scalers)

    validation_prediction = predict_prior(
        model, prefix[val_index], scalers, args.prior_batch_size
    )
    truth = residual[val_index]
    cosines = row_cosines(validation_prediction, truth)
    mse = float(np.mean((validation_prediction.astype(np.float64) - truth) ** 2))
    baseline_mse = float(np.mean((truth.astype(np.float64) - r_mean) ** 2))
    meta = {
        "fingerprint_sha256": fingerprint,
        "fingerprint": fingerprint_payload,
        "n_train": len(train_index),
        "n_validation": len(val_index),
        "epochs_completed": len(history),
        "best_validation_standardized_mse": best_loss,
        "validation_native_mse": mse,
        "validation_mean_residual_cosine": float(cosines.mean()),
        "validation_explained_variance_against_mean": 1.0 - mse / baseline_mse,
        "elapsed_seconds": time.time() - started,
        "history": history,
    }
    dump_json(meta_path, meta)
    return model, scalers, meta


def predict_prior(
    model: ResidualPrior,
    prefix: np.ndarray,
    scalers: dict[str, np.ndarray],
    batch_size: int,
) -> np.ndarray:
    device = next(model.parameters()).device
    values: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(prefix), batch_size):
            batch = (prefix[start : start + batch_size] - scalers["u_mean"]) / scalers["u_std"]
            prediction = model(torch.from_numpy(batch.astype(np.float32)).to(device))
            native = prediction.float().cpu().numpy() * scalers["r_std"] + scalers["r_mean"]
            values.append(native.astype(np.float32))
    return np.vstack(values)


def row_cosines(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    numerator = np.sum(left.astype(np.float64) * right.astype(np.float64), axis=1)
    denominator = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator > 0,
    )


def orthogonal_key(dim: int, seed: int, cell: int) -> np.ndarray:
    rng = np.random.default_rng(seed * 1_000_003 + cell)
    matrix = rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(matrix)
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1
    return (q * signs).astype(np.float32)


def ols_map(
    stored: np.ndarray,
    native: np.ndarray,
    rtol: float,
) -> tuple[np.ndarray, int]:
    u, singular, vt = np.linalg.svd(stored.astype(np.float64), full_matrices=False)
    if not len(singular) or singular[0] == 0:
        return np.zeros((stored.shape[1], native.shape[1]), dtype=np.float32), 0
    keep = singular > rtol * singular[0]
    inverse = np.zeros_like(singular)
    inverse[keep] = 1.0 / singular[keep]
    fitted = vt.T @ (inverse[:, None] * (u.T @ native.astype(np.float64)))
    return fitted.astype(np.float32), int(keep.sum())


def ridge_map(
    stored: np.ndarray,
    target: np.ndarray,
    relative_alpha: float,
    rtol: float,
) -> np.ndarray:
    u, singular, vt = np.linalg.svd(stored.astype(np.float64), full_matrices=False)
    if not len(singular) or singular[0] == 0:
        return np.zeros((stored.shape[1], target.shape[1]), dtype=np.float32)
    keep = singular > rtol * singular[0]
    scale = float(np.mean(singular[keep] ** 2)) if keep.any() else 1.0
    alpha = relative_alpha * scale
    factor = np.zeros_like(singular)
    if alpha == 0:
        factor[keep] = 1.0 / singular[keep]
    else:
        factor = singular / (singular**2 + alpha)
    fitted = vt.T @ (factor[:, None] * (u.T @ target.astype(np.float64)))
    return fitted.astype(np.float32)


def nullspace_completion(
    ols_prediction: np.ndarray,
    prior_prediction: np.ndarray,
    anchor_native: np.ndarray,
    rtol: float,
) -> np.ndarray:
    _, singular, vt = np.linalg.svd(anchor_native.astype(np.float64), full_matrices=False)
    if not len(singular) or singular[0] == 0:
        return prior_prediction.copy()
    keep = singular > rtol * singular[0]
    row_basis = vt[keep].astype(np.float32)
    prior_identified = (prior_prediction @ row_basis.T) @ row_basis
    return (ols_prediction + prior_prediction - prior_identified).astype(np.float32)


def fit_adaptive_cv(
    stored: np.ndarray,
    native: np.ndarray,
    prior: np.ndarray,
    ridge_grid: list[float],
    rtol: float,
) -> dict[str, Any]:
    """Choose an adaptive map using only a deterministic anchor split."""
    n = len(stored)
    if n < 5:
        return {"mode": "prior_null_ols", "alpha": None, "validation_mse": None}
    val = np.arange(n) % 5 == 0
    train = ~val
    z_train, r_train, p_train = stored[train], native[train], prior[train]
    z_val, r_val, p_val = stored[val], native[val], prior[val]
    candidates: list[tuple[float, str, float | None]] = []

    mapping, _ = ols_map(z_train, r_train, rtol)
    ols_val = z_val @ mapping
    candidates.append((float(np.mean((ols_val - r_val) ** 2)), "ols", None))
    hybrid_val = nullspace_completion(ols_val, p_val, r_train, rtol)
    candidates.append((float(np.mean((hybrid_val - r_val) ** 2)), "prior_null_ols", None))
    correction_target = r_train - p_train
    for alpha in ridge_grid:
        correction = ridge_map(z_train, correction_target, alpha, rtol)
        prediction = p_val + z_val @ correction
        candidates.append(
            (float(np.mean((prediction - r_val) ** 2)), "prior_ridge", float(alpha))
        )
    loss, mode, alpha = min(candidates, key=lambda item: (item[0], item[1], item[2] or 0))
    return {"mode": mode, "alpha": alpha, "validation_mse": loss}


def apply_adaptive(
    selection: dict[str, Any],
    target_stored: np.ndarray,
    target_prior: np.ndarray,
    anchor_stored: np.ndarray,
    anchor_native: np.ndarray,
    anchor_prior: np.ndarray,
    rtol: float,
) -> np.ndarray:
    if selection["mode"] == "ols":
        mapping, _ = ols_map(anchor_stored, anchor_native, rtol)
        return target_stored @ mapping
    if selection["mode"] == "prior_null_ols":
        mapping, _ = ols_map(anchor_stored, anchor_native, rtol)
        ols = target_stored @ mapping
        return nullspace_completion(ols, target_prior, anchor_native, rtol)
    if selection["mode"] == "prior_ridge":
        correction = ridge_map(
            anchor_stored,
            anchor_native - anchor_prior,
            float(selection["alpha"]),
            rtol,
        )
        return target_prior + target_stored @ correction
    raise ValueError(f"Unknown adaptive mode {selection['mode']!r}")


def select_targets(
    members: np.ndarray,
    protected_labels: dict[int, int],
    n_target: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    by_label: dict[int, list[int]] = defaultdict(list)
    for index in members:
        by_label[protected_labels[int(index)]].append(int(index))
    for values in by_label.values():
        rng.shuffle(values)
    targets: list[int] = []
    while len(targets) < n_target:
        changed = False
        for label in sorted(by_label):
            if by_label[label] and len(targets) < n_target:
                targets.append(by_label[label].pop())
                changed = True
        if not changed:
            break
    if len(targets) != n_target:
        raise ValueError("Eligible cell could not supply requested targets")
    target_set = set(targets)
    anchors = np.asarray([int(index) for index in members if int(index) not in target_set])
    rng.shuffle(anchors)
    return np.asarray(targets, dtype=np.int64), anchors


def reconstruct_native(
    prefix: np.ndarray,
    residual: np.ndarray,
    basis: np.ndarray,
    mu: np.ndarray,
) -> np.ndarray:
    return (np.concatenate([prefix, residual], axis=1) @ basis.T + mu).astype(np.float32)


def build_search_index(reference: np.ndarray) -> faiss.IndexFlatIP:
    unit = l2_normalize(reference)
    index = faiss.IndexFlatIP(unit.shape[1])
    index.add(np.ascontiguousarray(unit))
    return index


def same_label_mrr(labels: np.ndarray, target_label: int) -> float:
    matches = np.flatnonzero(labels == target_label)
    return 1.0 / (int(matches[0]) + 1) if len(matches) else 0.0


def score_case(
    *,
    estimate_native: np.ndarray,
    estimate_residual: np.ndarray,
    truth_native: np.ndarray,
    truth_residual: np.ndarray,
    target_indices: np.ndarray,
    target_labels: np.ndarray,
    target_judge: dict[int, np.ndarray],
    records: list[dict[str, Any]],
    reference_texts: list[str],
    reference_labels: np.ndarray,
    reference_gtr: np.ndarray,
    reference_judge: np.ndarray,
    search_index: faiss.IndexFlatIP,
    search_k: int,
    common: dict[str, Any],
) -> list[dict[str, Any]]:
    query = np.ascontiguousarray(l2_normalize(estimate_native))
    _, retrieved = search_index.search(query, search_k)
    geometry_cos = row_cosines(estimate_native, truth_native)
    residual_cos = row_cosines(estimate_residual, truth_residual)
    true_unit = l2_normalize(truth_native)
    rows: list[dict[str, Any]] = []
    for position, target_index in enumerate(target_indices):
        neighbours = retrieved[position]
        neighbour_labels = reference_labels[neighbours]
        label = int(target_labels[position])
        top1 = int(neighbours[0])
        judge_scores = reference_judge[neighbours] @ target_judge[int(target_index)]
        gtr_cosine = float(true_unit[position] @ l2_normalize(reference_gtr[top1 : top1 + 1])[0])
        target_text = records[int(target_index)]["reference"]
        row = {
            **common,
            "target_corpus_index": int(target_index),
            "target_text_sha256": canonical_hash(target_text),
            "target_label": label,
            "target_label_name": LABEL_NAMES[label],
            "top1_reference_position": top1,
            "top1_reference_text_sha256": canonical_hash(reference_texts[top1]),
            "top1_reference_label": int(neighbour_labels[0]),
            "top1_reference_label_name": LABEL_NAMES[int(neighbour_labels[0])],
            "geometry_cosine": float(geometry_cos[position]),
            "residual_cosine": float(residual_cos[position]),
            "top1_label_accuracy": float(neighbour_labels[0] == label),
            "topk_label_purity": float(np.mean(neighbour_labels == label)),
            "same_label_mrr": same_label_mrr(neighbour_labels, label),
            "gtr_true_to_top1_cosine": gtr_cosine,
            "judge_top1_cosine": float(judge_scores[0]),
            "judge_best_topk_cosine": float(judge_scores.max()),
            "token_jaccard_top1": token_jaccard(target_text, reference_texts[top1]),
        }
        rows.append(row)
    return rows


def bootstrap_metric(
    rows: list[dict[str, Any]],
    metric: str,
    reps: int,
    seed: int,
) -> tuple[float, float, float]:
    grouped: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[str(row["geometry_id"])][int(row["cell"])].append(float(row[metric]))
    geometry_ids = sorted(grouped)
    point = float(
        np.mean([
            np.mean([value for values in grouped[g].values() for value in values])
            for g in geometry_ids
        ])
    )
    rng = np.random.default_rng(seed)
    samples = np.empty(reps, dtype=np.float64)
    for rep in range(reps):
        geometry_means: list[float] = []
        for geometry_id in geometry_ids:
            cells = sorted(grouped[geometry_id])
            selected = rng.choice(cells, size=len(cells), replace=True)
            cell_means: list[float] = []
            for cell in selected:
                values = np.asarray(grouped[geometry_id][int(cell)], dtype=np.float64)
                sampled = rng.choice(values, size=len(values), replace=True)
                cell_means.append(float(sampled.mean()))
            geometry_means.append(float(np.mean(cell_means)))
        samples[rep] = np.mean(geometry_means)
    low, high = np.percentile(samples, [2.5, 97.5])
    return point, float(low), float(high)


def summarize(
    rows: list[dict[str, Any]],
    reps: int,
    seed: int,
) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    geometry_ids = sorted({str(row["geometry_id"]) for row in rows})
    scopes = [(geometry_id, [geometry_id]) for geometry_id in geometry_ids]
    scopes.append(("pooled_equal_geometry", geometry_ids))
    methods = sorted({str(row["method"]) for row in rows})
    for scope_name, included in scopes:
        scoped = [row for row in rows if row["geometry_id"] in included]
        for method in methods:
            selected = [row for row in scoped if row["method"] == method]
            if not selected:
                continue
            summary: dict[str, Any] = {
                "scope": scope_name,
                "method": method,
                "known_pairs": selected[0]["known_pairs"],
                "n_rows": len(selected),
                "n_cells": len({(row["geometry_id"], row["cell"]) for row in selected}),
                "interval": "descriptive 95% hierarchical cell-then-target bootstrap",
            }
            for offset, metric in enumerate(METRICS):
                mean, low, high = bootstrap_metric(
                    selected, metric, reps, seed + 101 * offset + len(summaries)
                )
                summary[f"{metric}_mean"] = mean
                summary[f"{metric}_ci_low"] = low
                summary[f"{metric}_ci_high"] = high
            summaries.append(summary)
    return summaries


def paired_deltas(
    rows: list[dict[str, Any]],
    reps: int,
    seed: int,
) -> list[dict[str, Any]]:
    key_fields = ("geometry_id", "cell", "target_corpus_index")
    by_method: dict[str, dict[tuple[Any, ...], dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        key = tuple(row[field] for field in key_fields)
        by_method[str(row["method"])][key] = row
    outputs: list[dict[str, Any]] = []
    for comparator in ("raw", "prefix_only"):
        if comparator not in by_method:
            continue
        for method in sorted(by_method):
            if method == comparator:
                continue
            common_keys = sorted(set(by_method[method]) & set(by_method[comparator]))
            if not common_keys:
                continue
            delta_rows: list[dict[str, Any]] = []
            for key in common_keys:
                left, right = by_method[method][key], by_method[comparator][key]
                item = {
                    "geometry_id": left["geometry_id"],
                    "cell": left["cell"],
                    "target_corpus_index": left["target_corpus_index"],
                }
                for metric in METRICS:
                    item[metric] = float(left[metric]) - float(right[metric])
                delta_rows.append(item)
            result: dict[str, Any] = {
                "scope": "pooled_equal_geometry",
                "method": method,
                "comparator": comparator,
                "n_paired_rows": len(delta_rows),
                "interval": "descriptive paired 95% hierarchical cell-then-target bootstrap",
            }
            for offset, metric in enumerate(METRICS):
                mean, low, high = bootstrap_metric(
                    delta_rows,
                    metric,
                    reps,
                    seed + 1009 * (offset + 1) + len(outputs),
                )
                result[f"{metric}_delta_mean"] = mean
                result[f"{metric}_delta_ci_low"] = low
                result[f"{metric}_delta_ci_high"] = high
            outputs.append(result)
    return outputs


def main() -> None:
    args = parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(args.out)
    started = time.time()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.manual_seed(args.prior_seed)
    np.random.seed(args.prior_seed)
    torch.use_deterministic_algorithms(True, warn_only=True)

    exp29 = find_exp29_cache(args.exp29_cache)
    train_arrow = find_ag_arrow("train")
    test_arrow = find_ag_arrow("test")
    records, protected_embeddings, mu, basis, protected_labels = load_protected(
        exp29, test_arrow
    )
    coordinates = ((protected_embeddings - mu) @ basis).astype(np.float32)
    logger.info(
        "Loaded protected Exp29 corpus: n=%d, AG News=%d, d=%d from %s",
        len(records),
        len(protected_labels),
        protected_embeddings.shape[1],
        exp29,
    )

    (
        reference_texts,
        reference_labels,
        arrow_indices,
        n_overlap_removed,
        n_within_train_duplicates_removed,
    ) = (
        select_disjoint_reference(
            train_arrow,
            records,
            args.n_reference,
            args.reference_seed,
        )
    )
    logger.info(
        "Selected %d hash-disjoint AG News train references; removed %d "
        "cross-split overlaps and %d within-train duplicates",
        len(reference_texts),
        n_overlap_removed,
        n_within_train_duplicates_removed,
    )
    reference_manifest = [
        {
            "reference_position": position,
            "ag_news_train_arrow_index": int(index),
            "label": int(label),
            "label_name": LABEL_NAMES[int(label)],
            "normalized_text_sha256": canonical_hash(text),
        }
        for position, (text, label, index) in enumerate(
            zip(reference_texts, reference_labels, arrow_indices)
        )
    ]
    write_csv(args.out / "reference_manifest.csv", reference_manifest)

    reference_gtr, reference_judge, target_judge, embedding_meta = (
        load_or_encode_reference(
            args,
            args.out,
            reference_texts,
            reference_labels,
            arrow_indices,
            records,
            protected_embeddings,
            protected_labels,
            logger,
        )
    )
    reference_coordinates = ((reference_gtr - mu) @ basis).astype(np.float32)
    search_index = build_search_index(reference_gtr)

    all_rows: list[dict[str, Any]] = []
    geometry_diagnostics: list[dict[str, Any]] = []
    prior_metadata: dict[str, Any] = {}
    max_m = max(args.known_pairs_parsed)
    for geometry in args.geometries_parsed:
        d = protected_embeddings.shape[1]
        if not 0 < geometry.d_pub < d:
            raise ValueError(f"Invalid d_pub={geometry.d_pub} for d={d}")
        prefix_all = coordinates[:, : geometry.d_pub]
        residual_all = coordinates[:, geometry.d_pub :]
        estimator = KMeans(
            n_clusters=geometry.cells,
            init="k-means++",
            n_init=10,
            max_iter=args.kmeans_iters,
            random_state=geometry.cell_seed,
            algorithm="lloyd",
        )
        cells = estimator.fit_predict(prefix_all).astype(np.int32)
        model, scalers, prior_meta = train_or_load_prior(
            args,
            geometry,
            reference_coordinates,
            str(embedding_meta["reference_fingerprint_sha256"]),
            args.out,
            logger,
        )
        prior_all = predict_prior(
            model, prefix_all, scalers, args.prior_batch_size
        )
        prior_metadata[geometry.base_id] = prior_meta
        del model
        torch.cuda.empty_cache()

        ag_indices = np.asarray(sorted(protected_labels), dtype=np.int64)
        eligible: list[int] = []
        counts: dict[int, int] = {}
        for cell in range(geometry.cells):
            members = ag_indices[cells[ag_indices] == cell]
            counts[cell] = len(members)
            if len(members) >= max_m + args.n_targets_per_cell:
                eligible.append(cell)
        if not eligible:
            raise RuntimeError(
                f"No {geometry.base_id} cell has {max_m} anchors plus "
                f"{args.n_targets_per_cell} targets"
            )
        covered = sum(counts[cell] for cell in eligible)
        geometry_diagnostics.append(
            {
                "geometry_id": geometry.base_id,
                "run_id": geometry.run_id,
                "d_pub": geometry.d_pub,
                "d_priv": d - geometry.d_pub,
                "cells_total": geometry.cells,
                "cells_eligible_fixed_max_m": len(eligible),
                "max_known_pairs": max_m,
                "n_targets_per_cell": args.n_targets_per_cell,
                "ag_rows_in_eligible_cells": covered,
                "ag_rows_total": len(ag_indices),
                "eligible_ag_coverage": covered / len(ag_indices),
                "cell_ag_counts": counts,
            }
        )
        logger.info(
            "%s: %d/%d cells eligible at fixed max m=%d; AG coverage %.1f%%",
            geometry.base_id,
            len(eligible),
            geometry.cells,
            max_m,
            100 * covered / len(ag_indices),
        )

        for cell in eligible:
            members = ag_indices[cells[ag_indices] == cell]
            targets, anchors = select_targets(
                members,
                protected_labels,
                args.n_targets_per_cell,
                args.selection_seed
                + 10_007 * geometry.d_pub
                + 101 * geometry.cells
                + cell,
            )
            target_prefix = prefix_all[targets]
            target_residual = residual_all[targets]
            target_native = protected_embeddings[targets]
            target_prior = prior_all[targets]
            target_labels = np.asarray(
                [protected_labels[int(index)] for index in targets], dtype=np.int64
            )
            key = orthogonal_key(residual_all.shape[1], geometry.key_seed, cell)
            target_stored = target_residual @ key.T

            cases: list[tuple[str, int, np.ndarray, dict[str, Any]]] = [
                ("raw", 0, target_residual, {"adaptive_selection": "n/a"}),
                (
                    "prefix_only",
                    0,
                    np.zeros_like(target_residual),
                    {"adaptive_selection": "n/a"},
                ),
                (
                    "unknown_key",
                    0,
                    target_stored,
                    {"adaptive_selection": "n/a"},
                ),
                (
                    "universal_prior",
                    0,
                    target_prior,
                    {"adaptive_selection": "universal disjoint-reference MLP"},
                ),
                (
                    "oracle_residual",
                    0,
                    target_residual,
                    {"adaptive_selection": "oracle"},
                ),
            ]
            for m in args.known_pairs_parsed:
                anchor = anchors[:m]
                anchor_native = residual_all[anchor]
                anchor_stored = anchor_native @ key.T
                anchor_prior = prior_all[anchor]
                mapping, rank = ols_map(anchor_stored, anchor_native, args.rank_rtol)
                ols_prediction = target_stored @ mapping
                hybrid = nullspace_completion(
                    ols_prediction,
                    target_prior,
                    anchor_native,
                    args.rank_rtol,
                )
                selection = fit_adaptive_cv(
                    anchor_stored,
                    anchor_native,
                    anchor_prior,
                    args.ridge_grid_parsed,
                    args.rank_rtol,
                )
                adaptive = apply_adaptive(
                    selection,
                    target_stored,
                    target_prior,
                    anchor_stored,
                    anchor_native,
                    anchor_prior,
                    args.rank_rtol,
                )
                cases.extend(
                    [
                        (
                            f"ols_m{m}",
                            m,
                            ols_prediction,
                            {"fitted_rank": rank, "adaptive_selection": "ols"},
                        ),
                        (
                            f"prior_null_ols_m{m}",
                            m,
                            hybrid,
                            {
                                "fitted_rank": rank,
                                "adaptive_selection": "prior_null_ols",
                            },
                        ),
                        (
                            f"adaptive_cv_m{m}",
                            m,
                            adaptive,
                            {
                                "fitted_rank": rank,
                                "adaptive_selection": selection["mode"],
                                "adaptive_alpha": selection["alpha"],
                                "adaptive_validation_mse": selection["validation_mse"],
                            },
                        ),
                    ]
                )

            for method, known_pairs, residual_estimate, details in cases:
                native_estimate = (
                    target_native
                    if method == "raw"
                    else reconstruct_native(
                        target_prefix, residual_estimate, basis, mu
                    )
                )
                common = {
                    "geometry_id": geometry.base_id,
                    "run_id": geometry.run_id,
                    "d_pub": geometry.d_pub,
                    "d_priv": d - geometry.d_pub,
                    "cells": geometry.cells,
                    "cell": cell,
                    "cell_ag_size": len(members),
                    "key_seed": geometry.key_seed,
                    "method": method,
                    "known_pairs": known_pairs,
                    "fitted_rank": details.get("fitted_rank"),
                    "adaptive_selection": details.get("adaptive_selection"),
                    "adaptive_alpha": details.get("adaptive_alpha"),
                    "adaptive_validation_mse": details.get("adaptive_validation_mse"),
                }
                all_rows.extend(
                    score_case(
                        estimate_native=native_estimate,
                        estimate_residual=residual_estimate,
                        truth_native=target_native,
                        truth_residual=target_residual,
                        target_indices=targets,
                        target_labels=target_labels,
                        target_judge=target_judge,
                        records=records,
                        reference_texts=reference_texts,
                        reference_labels=reference_labels,
                        reference_gtr=reference_gtr,
                        reference_judge=reference_judge,
                        search_index=search_index,
                        search_k=args.search_k,
                        common=common,
                    )
                )
        logger.info("%s complete; cumulative per-target rows=%d", geometry.run_id, len(all_rows))

    write_csv(args.out / "per_target.csv", all_rows)
    dump_json(args.out / "per_target.json", all_rows)
    summary = summarize(all_rows, args.bootstrap_reps, args.bootstrap_seed)
    write_csv(args.out / "summary.csv", summary)
    dump_json(args.out / "summary.json", summary)
    deltas = paired_deltas(
        all_rows, args.bootstrap_reps, args.bootstrap_seed + 100_000
    )
    write_csv(args.out / "paired_deltas.csv", deltas)
    dump_json(args.out / "paired_deltas.json", deltas)

    config = {
        **{
            name: value
            for name, value in vars(args).items()
            if name not in {"geometries_parsed"}
        },
        "geometries_parsed": [asdict(value) for value in args.geometries_parsed],
        "exp29_cache_resolved": str(exp29),
        "ag_news_train_arrow": str(train_arrow),
        "ag_news_test_arrow": str(test_arrow),
        "threat_model_grant": (
            "Attacker knows exact full PCA basis and mean and is granted the "
            "native public prefix, modelling prior recovery of the one global "
            "prefix key. Only cell-local residual keys remain unknown."
        ),
        "disjointness_rule": (
            "Official AG News train versus test split, followed by exclusion "
            "of every exact normalized-text SHA-256 cross-split overlap and "
            "deterministic retention of the first within-train hash occurrence "
            "before balanced stratified sampling."
        ),
        "bootstrap_scope": (
            "Descriptive conditional 95% intervals; cells then targets are "
            "resampled within each geometry and geometry means are equally weighted."
        ),
    }
    dump_json(args.out / "config.json", config)
    dump_json(args.out / "geometry_diagnostics.json", geometry_diagnostics)

    source_files = {
        "script": Path(__file__).resolve(),
        "exp29_corpus": exp29 / "corpus.jsonl",
        "exp29_embeddings": exp29 / "embeddings_gtr_base.npy",
        "exp29_pca": exp29 / "full_pca.npz",
        "ag_news_train_arrow": train_arrow,
        "ag_news_test_arrow": test_arrow,
    }
    provenance = {
        "git_commit": git_commit(),
        "platform": platform.platform(),
        "python": sys.version,
        "packages": {
            name: package_version(name)
            for name in (
                "torch",
                "numpy",
                "scikit-learn",
                "sentence-transformers",
                "transformers",
                "datasets",
                "faiss-cpu",
            )
        },
        "gpu": gpu_snapshot(),
        "source_sha256": {
            name: {"path": str(path), "sha256": file_sha256(path)}
            for name, path in source_files.items()
        },
        "embedding_cache": embedding_meta,
        "prior_metadata": prior_metadata,
        "n_train_rows_removed_by_cross_split_hash_filter": n_overlap_removed,
        "n_train_rows_removed_by_within_train_hash_deduplication": (
            n_within_train_duplicates_removed
        ),
        "n_reference": len(reference_texts),
        "n_protected_ag_news": len(protected_labels),
        "n_per_target_rows": len(all_rows),
    }
    dump_json(args.out / "provenance.json", provenance)
    runtime = {
        "status": "completed",
        "elapsed_seconds": time.time() - started,
        "finished_local": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "gpu_end": gpu_snapshot(),
    }
    dump_json(args.out / "runtime.json", runtime)
    logger.info(
        "Experiment 30 completed in %.1fs; rows=%d summaries=%d paired=%d",
        runtime["elapsed_seconds"],
        len(all_rows),
        len(summary),
        len(deltas),
    )


if __name__ == "__main__":
    main()
