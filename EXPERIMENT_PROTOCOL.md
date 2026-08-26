# Experimental protocol lock

This file records the analysis plan for Experiments 30--32 after their
end-to-end smoke tests and before any completed full run. It is a
pre-analysis protocol lock, not a prospective preregistration. The
machine-readable record, including exact commands, script hashes, fixed
grids, seeds, margins and interpretation rules, is
`results/protocol_lock_2026-07-30.json`.

The lock has three purposes:

1. prevent outcome-driven changes to the adaptive attack, design ablation or
   utility margins;
2. preserve negative as well as positive results;
3. make the boundary between measured evidence and broader security claims
   explicit.

The smoke outputs are retained only as executable checks. They are not used
in the manuscript's numerical conclusions. Full-run outputs live in
`results/exp30_adaptive_semantic`, `results/exp31_design_ablation` and
`results/exp32_noninferiority`.

The first Experiment 30 full command stopped before encoding or analysis
because the fixed reference sample contained duplicate normalized texts.
The narrowly scoped, pre-analysis deduplication repair is recorded without
overwriting the original lock in
`results/protocol_amendment_01_exp30_dedup_2026-07-30.json`.
