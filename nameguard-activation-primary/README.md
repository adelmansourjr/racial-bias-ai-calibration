# Activation-only scoring as the primary test

**Reference change.** This controlled pilot uses three output-blinded AI readers. The researcher delegated labelling before providing any judgements. There are no human labels. Read the [amendment](REVIEW-CHANGE.md) alongside the [original protocol](PROTOCOL.md).

The primary scorer applies the existing frozen linear head to protected Qwen block 12 and 24 activations at a strict cutoff above 0.50. It has no phrase override. The earlier 88.8% was a secondary comparison on other documents. This run compares with native named Qwen on 40 additional excerpts, retaining all names and all disagreements.

The [pre-inference plan](results/plan.json) commits to the earlier model, source files, new cohort, reference files and analysis design. The plan was locked locally before running the model. Public code contains no CV excerpts, review quotes, per-record predictions or model weights.
