# Experiment 32: utility non-inferiority

The experiment recomputes paired per-query raw and SHARD metrics.
The null is `mean(SHARD - raw) <= -margin`. The default margins
(0.01 nDCG@10 and 0.02 Recall@100) were inherited from the
pre-existing Experiment 27 utility-matching protocol.

Case-level p-values use a boundary-null paired query bootstrap.
Holm adjustment controls family-wise error over all case,
candidate-count and metric hypotheses. Equal-case macro results
are reported separately and do not replace the multiplicity-aware
case results.

Completed 40 hypotheses in 96.2 seconds.

Machine-readable outputs:

- `hypotheses.json/csv`: case-level tests and Holm decisions;
- `macro_hypotheses.json/csv`: stratified equal-case macro tests;
- `per_query_metrics.npz`: raw, SHARD and paired differences;
- `case_summaries.json`: PCA and geometry diagnostics;
- `input_manifest.json`: cache provenance;
- `config.json` and `run_info.json`: frozen protocol and runtime.
