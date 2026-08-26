# Reproducing the corrected SHARD audit

The repository includes the manuscript, scripts, configurations, summaries,
per-seed measurements, and run logs. Large embedding caches are not committed.
The current manuscript relies on corrective and additional Experiments
23--32; Experiments 12--22 remain available for provenance and baseline
characterization.

## 1. Environment

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The geometry, alignment, linkage, DP and plotting code uses NumPy, SciPy,
scikit-learn, pandas, psutil and Matplotlib. Experiment 26 additionally uses
`tenseal==0.3.16`; Experiment 29 uses the frozen PyTorch/Transformers/Vec2Text
environment recorded in its result directory and an NVIDIA GPU. Experiment 30
uses PyTorch, Transformers, Datasets and SentenceTransformers with the exact
versions and checkpoint revisions recorded in its provenance. Encoding new
BEIR/MIRACL caches also requires PyTorch, Transformers, and Datasets.

## 2. Data

Set `SHARD_DATA` to the embedding-cache directory described in
[`data_manifest.md`](data_manifest.md):

```bash
export SHARD_DATA=/path/to/corpus_cache
```

On Windows PowerShell:

```powershell
$env:SHARD_DATA = 'D:\path\to\corpus_cache'
```

The code also recognizes the legacy cache locations documented in
`shard/paths.py`. Cached BEIR and MIRACL arrays are intentionally excluded from
the public repository because of their size.

## 3. Corrective experiments

Run from the repository root:

```bash
python shard/test_shard.py
python shard/exp23_corrected_score.py
python shard/exp24_partial_alignment.py
python shard/exp25_cross_release_linkage.py
python shard/exp26_ckks_blocksimd.py
python shard/exp27_formal_dp_baseline.py
python shard/exp28_cross_release_churn.py
python shard/exp29_shard_vec2text.py
python shard/exp30_adaptive_semantic.py --profile full \
  --exp29-cache /path/to/full/exp29/cache
python shard/exp31_design_ablation.py --data-root /path/to/corpus_cache \
  --hash-inputs --force
python shard/exp32_noninferiority.py --beir-cache /path/to/beir/cache \
  --miracl-cache /path/to/miracl/cache --candidate-counts 200,400 \
  --bootstrap 10000 --hash-inputs --force
python shard/make_fig_corrected_audit.py
python shard/make_fig_maximal_program.py
python shard/make_fig_exp30_adaptive.py
python shard/make_fig_experiments.py
```

Outputs:

| Experiment | Directory | Purpose |
|---|---|---|
| 23 | `results/exp23_corrected_score/` | Corrected query/document score, BEIR/MIRACL utility, paired-bootstrap intervals |
| 24 primary | `results/exp24_partial_alignment_main_v2/` | Rank-deficient Procrustes, minimum-norm OLS, ridge, and polar estimators |
| 24 low-anchor | `results/exp24_partial_alignment_lowm/` | Extension down to 4--16 global pairs |
| 25 | `results/exp25_cross_release_linkage/` | Norm, Gram, prefix, quantization, and perturbation linkage controls |
| 26 | `results/exp26_ckks_blocksimd/` | Actual TenSEAL/SEAL phase timings, traffic, errors and block packing |
| 27 | `results/exp27_formal_dp_baseline/` | Analytic Gaussian calibration, utility and native-gallery linkage |
| 28 | `results/exp28_cross_release_churn/` | Partial-overlap, insert/delete-churn and quantization linkage |
| 29 | `results/exp29_shard_vec2text/` | GPU text-inversion outcomes for raw and SHARD alignment views |
| 30 | `results/exp30_adaptive_semantic/` | Adaptive residual recovery and hash-disjoint semantic lookup |
| 31 | `results/exp31_design_ablation/` | Public-prefix and partition-design ablation |
| 32 | `results/exp32_noninferiority/` | Paired query-level non-inferiority decisions with Holm correction |
| figures | `results/maximal_program_figures/` | Deterministic CKKS, DP and churn PDF/PNG plots |
| experiment figures | `paper/figs/fig_{adaptive_semantic,design_ablation,noninferiority}.pdf` | Adaptive-semantic, design-ablation, and non-inferiority figures |

The main checks to expect are:

- corrected full scoring reproduces the raw rank in float64; centering the
  scoring query caused up to 0.080 nDCG loss;
- minimum-norm OLS first exceeds residual-gallery R@1 = 0.9 at global budgets
  32, 512, 2,048, and 8,192 for `C = 1, 16, 64, 256`, corresponding to about
  32--36 anchors in the average target cell and zero full-key-rank coverage;
- at `N = 10,000`, clean norm-rank linkage is 0.9957 for cell keys and 0.9943
  for micro-keys; cell Gram linkage and full-view prefix linkage are 0.9993.
- block-SIMD cuts median query upload by 74--87% at `K=128`, but the measured
  p50 latency rises by 14--26% because per-candidate encrypted responses remain;
- at `epsilon=1`, the formal Gaussian release reaches at most 0.011 nDCG@10;
  only 3/8 strict SHARD-utility matches occur on the finite grid, all at
  `epsilon=32768` with linkage R@1 at least 0.995;
- under 25--100% release overlap, clean prefix and norm still link persistent
  rows almost perfectly, while cell-Gram linkage degrades with churn.
- in the strengthened GTR outcome audit, largest-cell mean token-F1 is 0.665
  for raw geometry, 0.242 for an unknown key, 0.433 for prefix-only and 0.450
  for eight-pair OLS; raw itself recovers no exact unique email or phone, so
  the PII diagnostic is explicitly inconclusive.
- on a 40,000-record hash-disjoint reference set, Experiment 30 raises pooled
  residual cosine from 0.189 for eight-pair OLS to 0.225 for adaptive
  selection, but the independent semantic-judge score remains effectively
  unchanged because the public prefix already dominates semantic lookup;
- Experiment 31 completes 81 structural prefix/partition configurations:
  balancing removes cell-size skew but increases active-key fan-out, while a
  random balanced partition nearly removes same-cell semantic co-location at
  the cost of touching about 61/64 cells at `K=200`;
- at the primary `K=200`, Experiment 32 establishes Holm-corrected
  non-inferiority in 7/10 nDCG@10 cases and 3/10 Recall@100 cases. The
  equal-case macro nDCG difference is -0.0027 and passes, while the macro
  Recall@100 difference is -0.0196 and does not.

These findings supersede the interpretations previously attached to
Experiments 13, 19, 20, 21, and 22. In particular, the old full-rank gate is
not a de-anonymization threshold, the cosine-only cross-key test is not an
unlinkability test, and the uncalibrated Gaussian perturbation is not a DP
mechanism.

## 4. Figures and manuscripts

Regenerate the corrected vector/PDF and PNG figures:

```bash
python shard/make_fig_corrected_audit.py
python shard/make_fig_maximal_program.py
python shard/make_fig_experiments.py
```

Build the canonical manuscript:

```bash
cd paper
pdflatex -interaction=nonstopmode -halt-on-error paper_en.tex
pdflatex -interaction=nonstopmode -halt-on-error paper_en.tex
pdflatex -interaction=nonstopmode -halt-on-error paper_en.tex
```

Generate and build the JISA review wrapper:

```bash
cd jisa
python sync_from_canonical.py
pdflatex -interaction=nonstopmode -halt-on-error paper_jisa.tex
pdflatex -interaction=nonstopmode -halt-on-error paper_jisa.tex
pdflatex -interaction=nonstopmode -halt-on-error paper_jisa.tex
```

`jisa/sync_from_canonical.py` copies the scientific body and bibliography from
`paper/paper_en.tex` and applies only review-layout formatting.

Then create deterministic arXiv and JISA source archives:

```bash
cd ..
python shard/build_release_bundles.py
```

The products are written to `dist/`. The tagged public release additionally
contains the frozen supplementary data-and-code archive used for submission.

## 5. Scope of the audit

Experiment 26 is a measured local CKKS implementation: its online latency
includes transform, packing, encryption, serialization, ct--pt evaluation,
response serialization, decryption and ranking checks. It excludes network
RTT/TLS, ANN latency and concurrent clients. The server emits one ciphertext
per candidate, so packed multi-score output is not claimed.

Experiment 27 is central DP for document-vector content under fixed-size
replacement adjacency and public participation. It is not an add/remove
membership guarantee, does not protect queries, and assumes public or
independently trained preprocessing parameters. Repeated releases compose.

Experiment 28 inserts and deletes rows but does not change the embedding of a
persistent document. Experiment 29 is tied to its named GTR/Vec2Text
checkpoints and intentionally grants the observer the exact PCA basis and
corpus mean. Its native GTR vectors are unnormalised to match the public
corrector. Neither result is a universal claim about all embedding drift or
all learned reconstruction models; the evaluator-selected PII cohort and
repeated-name recall are kept separate from exact unique email/phone recovery.

Experiment 30 is a conditional AG News/GTR study with two SHARD geometries.
Its reference texts are unique by normalized-text SHA-256 and disjoint from
the protected split, and its independent semantic judge is automatic rather
than a human evaluation. It is not a direct end-to-end reproduction of ALGEN,
ZSInvert, or LAGO. Experiment 31 is a controlled e5-small design ablation, not
a claim that every encoder will order the design choices identically.
Experiment 32 uses margins inherited from Experiment 27; it reports every
failed or inconclusive case instead of turning the exact scoring identity into
a broad two-stage utility claim.

The pre-analysis lock and its pre-analysis Experiment 30 deduplication
amendment are documented in `EXPERIMENT_PROTOCOL.md` and under `results/`.
