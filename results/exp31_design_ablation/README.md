# Experiment 31: SHARD design ablation

This experiment crosses public-prefix designs with partition rules.
Task ordering uses only a disjoint calibration-query split. Exact
full-space reranking is unchanged; prefix choice affects routing and
public leakage, while partition choice affects compartmentalisation
and the number of active cell keys.

The minimum-norm OLS result is evaluated as projection onto the
same-cell anchor span. This is algebraically identical for every
orthogonal secret cell key, so no particular key draw is favoured.

Outputs:

- `utility_summary.json/csv` and `per_query_utility.npz`;
- `partition_summary.json/csv`;
- `alignment_summary.json/csv`;
- `design_diagnostics.json` and `input_manifest.json`;
- `config.json`, `run_info.json`, and `run.log`.

Completed in 93.3 seconds.
