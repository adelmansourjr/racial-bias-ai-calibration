# Exact Name-Field Noninterference in Language-Model Screening

**Adel Mansour · Technical research preprint · revised 30 December 2026**

[Read the PDF](https://github.com/adelmansourjr/racial-bias-ai-calibration/raw/refs/heads/main/nameguard-paper/nameguard-preprint.pdf) · [Download the LaTeX source archive](https://github.com/adelmansourjr/racial-bias-ai-calibration/raw/refs/heads/main/nameguard-paper/nameguard-latex-source.zip) · [Manuscript build checks](https://github.com/adelmansourjr/racial-bias-ai-calibration/actions/workflows/nameguard-paper.yml)

The report derives a conditional noninterference guarantee for a frozen scoring path and tests it on real résumé excerpts and a public evidence benchmark. Its front matter includes a linked table of contents, lists of figures and tables, abbreviations, notation and a vocabulary. The source includes all eight TikZ figures, nine tables, the bibliography and the replication appendix.

The [boundary repair study](https://github.com/adelmansourjr/racial-bias-ai-calibration/tree/main/nameguard-boundary-repair) adds admission-aware checks, a proof for minimum additional embedding lookups, repeated-name generation and a real-text replication. Its 595/595 admission count includes explicit homonym review. Protected A/B agreement with a single annotator was lower than for the ordinary model.

On [160 additional CV excerpts](https://github.com/adelmansourjr/racial-bias-ai-calibration/tree/main/nameguard-accuracy-recovery), the ordinary model averaged 79.1% agreement with three AI readers. A protected hybrid agreed on 84.4%, with uncertainty spanning zero gain. The secondary activation-only head reached 88.8%. Its score was identical across names for every CV. The same trained head on ordinary named states reached 88.1% and changed its binary decision on nine CVs. The study separates predictive improvement from name-field isolation.

A [further pilot on 40 new CVs](https://github.com/adelmansourjr/racial-bias-ai-calibration/tree/main/nameguard-activation-primary) made the activation-only head the primary policy. Its 87.5% agreement exceeded native Qwen’s 82.5% on this sample. The interval for the gain included zero. In an exploratory check, removing the final period from one name raised native agreement to 85.0%, with no change to the protected result. The revised protocol used AI reviewers and supplies no independent human labels.

In the [full-name test](https://github.com/adelmansourjr/racial-bias-ai-calibration/tree/main/nameguard-full-name-study) on 825 additional CVs, agreement with the AI majority rose from 84.73% for native A/B to 92.85% for the protected readout. The paired gain was 8.12 points (95% bootstrap interval 5.82 to 10.45). Native decisions varied across names on 83 CVs. All 4,125 protected scores and generated explanations matched within each CV. Applying the same fitted head to ordinary named states yielded 93.19% with 14 decision changes. Section 9 separates task agreement from name stability.

## Build the PDF

Extract the source archive or enter the `nameguard-paper` directory of a clone. Use TeX Live with Latin Modern, TikZ and `latexmk`. No model or dataset is needed to typeset the paper.

```sh
latexmk -pdf -halt-on-error -interaction=nonstopmode manuscript.tex
```

From a repository clone, `python3 nameguard-paper/verify.py` checks key reported counts against the archived results and independently verifies the finite audit bound and fidelity identities. Install `pypdf` and add `--build-dir nameguard-paper` to check the compiled PDF's navigation and layout diagnostics as well.

## Research artifacts

- [Real résumé evidence study](https://github.com/adelmansourjr/racial-bias-ai-calibration/tree/d51b96f96982bc41a42b368af6d38d459b2a95d5/nameguard-real-evidence) documents the paired experiment, reference labels, and released aggregates.
- [Public evidence study](https://github.com/adelmansourjr/racial-bias-ai-calibration/tree/d51b96f96982bc41a42b368af6d38d459b2a95d5/nameguard-risk-study) contains the protocols, case IDs, finite audit and CPU replay.
- [Runtime and admission study](https://github.com/adelmansourjr/racial-bias-ai-calibration/tree/d51b96f96982bc41a42b368af6d38d459b2a95d5/nameguard-peer-review) contains the checkpoint reconstruction and capability controls.

The original archives are pinned to the experimental commit. The boundary repair and readout studies archive their own source hashes. The readout table and figure are generated from public aggregate counts. Run `python3 nameguard-paper/readout_artifacts.py` in a full clone to check both. The latest report package is maintained on the default branch. The report is a venue-neutral preprint.

[Article-held-out follow-up](https://github.com/adelmansourjr/racial-bias-ai-calibration/blob/main/nameguard-paper/article-holdout/ARTICLE_HOLDOUT_REPORT.md) compares verification rules at a matched workload and bounds the best possible coverage of an extraction-only filter.

[Exact rationale selection on SciFact](https://github.com/adelmansourjr/racial-bias-ai-calibration/blob/main/nameguard-paper/certified-rationale-retrieval/README.md) compares dense and sparse evidence ranking at the same two-sentence budget.
