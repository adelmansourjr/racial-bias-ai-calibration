# Exact Name-Field Noninterference in Language-Model Screening

**Adel Mansour · Technical research preprint · revised 29 December 2026**

[Read the PDF](https://github.com/adelmansourjr/racial-bias-ai-calibration/raw/refs/heads/main/nameguard-paper/nameguard-preprint.pdf) · [Download the LaTeX source archive](https://github.com/adelmansourjr/racial-bias-ai-calibration/raw/refs/heads/main/nameguard-paper/nameguard-latex-source.zip) · [Manuscript build checks](https://github.com/adelmansourjr/racial-bias-ai-calibration/actions/workflows/nameguard-paper.yml)

The report derives a conditional noninterference guarantee for a frozen scoring path and tests it on real résumé excerpts and a public evidence benchmark. Its front matter includes a linked table of contents, lists of figures and tables, abbreviations, notation and a vocabulary. The source includes all six TikZ figures, six tables, the bibliography and the replication appendix.

The [boundary repair study](https://github.com/adelmansourjr/racial-bias-ai-calibration/tree/main/nameguard-boundary-repair) adds admission-aware checks, a proof for minimum additional embedding lookups, repeated-name generation and a real-text replication. Its 595/595 admission count includes explicit homonym review. Protected A/B agreement with a single annotator was lower than for the ordinary model.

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

The original archives are pinned to the experimental commit. Follow-up records and their source hashes live in the boundary repair study. The latest report package is maintained on the default branch. The report is a venue-neutral preprint.

[Article-held-out follow-up](https://github.com/adelmansourjr/racial-bias-ai-calibration/blob/main/nameguard-paper/article-holdout/ARTICLE_HOLDOUT_REPORT.md) compares verification rules at a matched workload and bounds the best possible coverage of an extraction-only filter.

[Exact rationale selection on SciFact](https://github.com/adelmansourjr/racial-bias-ai-calibration/blob/main/nameguard-paper/certified-rationale-retrieval/README.md) compares dense and sparse evidence ranking at the same two-sentence budget.
