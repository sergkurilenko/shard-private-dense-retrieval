# SHARD: cell-keyed residual splitting for alignment-resistant private dense retrieval

This is the standalone reproducibility repository for Sergey Kurilenko's
SHARD study ([arXiv:2606.27976](https://arxiv.org/abs/2606.27976)). It
contains the canonical manuscript, the JISA submission source, SHARD code,
and the curated outputs supporting the reported experiments.

SHARD splits centred PCA document coordinates into a public routing prefix
and a residual protected by cell-local orthogonal keys. Corrected scoring
preserves the raw ranking, while the experiments show a deliberately limited
security result: cell keys compartmentalise alignment evidence but do not
provide differential privacy, unlinkability, cancellable templates, or
cryptographic document privacy.

## Repository map

- [paper/paper_en.pdf](paper/paper_en.pdf) — canonical article PDF.
- [paper/paper_en.tex](paper/paper_en.tex) — canonical LaTeX source.
- [jisa/](jisa/) — synchronized Elsevier/JISA review source and cover letter.
- [shard/](shard/) — construction, attack, utility, CKKS, and plotting code.
- [results/](results/) — curated SHARD outputs for Experiments 12–29.
- [docs/reproduce.md](docs/reproduce.md) — reproduction commands.
- [docs/data_manifest.md](docs/data_manifest.md) — external-data boundary.

The SVD/rotation/PQ comparison baseline is not duplicated here. Its code,
outputs, and full analysis live in the companion repository
[hybrid-privacy-aware-semantic-search](https://github.com/sergkurilenko/hybrid-privacy-aware-semantic-search).
Three static baseline figures used for comparison are retained with explicit
attribution in the manuscript.

## Quick checks

Create an environment with Python 3.11, install requirements, and run:

    python shard/test_shard.py
    python -m compileall -q shard

To regenerate current figures and manuscripts:

    python shard/make_fig_corrected_audit.py
    python shard/make_fig_maximal_program.py
    make paper
    make jisa

Large embedding caches and third-party corpus text are intentionally omitted.
The scripts regenerate them from the sources and revisions recorded in
[docs/data_manifest.md](docs/data_manifest.md). EXP29 publishes numeric
aggregates, configurations, IDs, and hashes, but not redistributed AG News
text or decoded case-level text.

## Citation

    @misc{kurilenko2026shard,
      author        = {Kurilenko, Sergey},
      title         = {SHARD: Cell-Keyed Residual Splitting for
                       Alignment-Resistant Private Dense Retrieval},
      year          = {2026},
      eprint        = {2606.27976},
      archivePrefix = {arXiv},
      doi           = {10.48550/arXiv.2606.27976}
    }

Code and documentation are licensed under [MIT](LICENSE). The manuscript and
original figures are licensed separately under
[CC BY 4.0](LICENSE-MANUSCRIPT).

The pre-split history and canonical source commit are recorded in
[PROVENANCE.md](PROVENANCE.md).
