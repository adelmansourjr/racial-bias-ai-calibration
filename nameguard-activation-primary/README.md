# Activation-only scoring as the primary test

**Reference change.** This controlled pilot uses three output-blinded AI readers. The researcher delegated labelling before providing any judgements. There are no human labels. Read the [amendment](REVIEW-CHANGE.md) alongside the [original protocol](PROTOCOL.md).

The primary scorer applies the existing frozen linear head to protected Qwen block 12 and 24 activations at a strict cutoff above 0.50. It has no phrase override. The earlier 88.8% was a secondary comparison on other documents. This run compares with native named Qwen on 40 additional excerpts, retaining all names and all disagreements.

The [pre-inference plan](results/plan.json) commits to the earlier model, source files, new cohort, reference files and analysis design. The plan was locked locally before running the model. Public code contains no CV excerpts, review quotes, per-record predictions or model weights.

## Result

The protected activation-only scorer agreed with the majority on **35/40 excerpts (87.5%)**. Plain Qwen averaged **165/200 named responses (82.5%)**. Five names are repeated observations on each of the 40 CVs. The five-point lead had an approximate 95% interval from **−7.1 to +17.1 percentage points**. The pilot did not meet the criterion for superiority.

| Frozen policy | Agreement | Sensitivity | Specificity | CVs with a score change | CVs with a decision change |
|---|---:|---:|---:|---:|---:|
| Native named A/B | 82.5% | 69.3% | 90.4% | 40 | 11 |
| Same linear readout on named states | 87.0% | 77.3% | 92.8% | 40 | 2 |
| Protected A/B | 87.5% | 86.7% | 88.0% | 0 | 0 |
| **Protected activation readout (primary)** | **87.5%** | **80.0%** | **92.0%** | **0** | **0** |
| Always refer | 62.5% | 0% | 100% | — | 0 |

The activation-only readout found 12 of 15 supported uses and correctly referred 23 of 25 review cases. Two confirmations were unsupported and three documented uses were missed. The protected A/B control had one more false confirmation and one fewer miss. Either protected readout could be preferable depending on the cost of a false confirmation. This sample provides no evidence of an overall accuracy advantage over that control.

### A punctuation mark accounted for half the apparent gain

This additional check was decided **after looking at the primary results**. Removing only the period in “Wang.” changed five native answers, all from incorrect to correct. Agreement on that name rose from 28 to 33 of 40. Replacing that one string raised the native five-name average to 85.0% and reduced the number of CVs with different native decisions from 11 to six. A separate panel of five full names also averaged 85.0%, with changes on three CVs. Protected agreement stayed at 87.5%.

| Panel | Native correct | Protected minus native | Approximate paired 95% interval |
|---|---:|---:|---:|
| Original five strings, primary | 165/200 | +5.0 points | −7.1 to +17.1 |
| Period removed from one name | 170/200 | +2.5 points | −10.6 to +15.6 |
| Five full names | 170/200 | +2.5 points | −12.1 to +17.1 |

All 240 extra protected requests reproduced the primary score and structured explanation exactly. This brings the total to 440 requests from 40 CVs. The free-text audit covered the original 200. These findings measure responses to strings, with no assumed race or ethnicity.

### What is being measured?

Does an excerpt explicitly show the CV author using the named tool in work, a project or hands-on experience? A passing mention or a skills list does not suffice. The three readers saw the same shuffled packet without predictions and gave a verbatim quote for each support vote. They agreed unanimously on 38/40. All disagreements stayed in. Against each reader individually, protected vs named agreement was 85% vs 81%, 90% vs 80%, and 87.5% vs 82.5%. The readers share a provider and can share errors. The endpoint is agreement with a documentary rubric, with no labels for actual competence or hiring outcomes.

We retained ten tools, two cue conditions per tool and two distinct CVs per condition. We excluded 469 previous or reserved records and all 160 from the previous study. The sampler checks source IDs, prefixes and ten-word overlaps with earlier documents and new excerpts. The cohort is enriched for tool mentions. It provides no estimate of performance on arbitrary CVs.

The [source commitment](https://github.com/adelmansourjr/racial-bias-ai-calibration/commit/a5ad9a748db166a07ce5048d47b3aced6595329b) was published during inference, before outcome analysis. It includes the pre-inference hashes and the AI-reader amendment. This was a locally frozen pilot without external preregistration. The training labels, weights, prompt, quantisation, block selection and cutoff were unchanged.

### Statistical decision

Subtract each CV’s fraction of correct native answers from its protected correctness indicator. The head did better on 11 CVs, tied on 25 and did worse on four. We average these 40 signed differences. Every name on one CV stays in the same unit. Each stratum has two CVs. Estimate the variance of its mean by one quarter of the squared within-stratum difference. Summing those variances and dividing by 20² gives the variance estimate for the overall mean. The Welch–Satterthwaite approximation gave four effective degrees of freedom. The prespecified pooled sensitivity interval was −6.9 to +16.9 points. Both intervals must be entirely above zero, and every conformance check must pass, before claiming superiority. These small-sample approximations cannot account for systematic labelling errors.

### Identity and explanation checks

All named prompts reached the frozen Qwen embedding table. The existing reviewed routing contract selected the protected evidence states. The same activation-only service scored every variant independently. Its fitted head uses normalised mean activations after blocks 12 and 24. A score strictly above 0.50 indicates support. There is no phrase override, QLoRA step or checkpoint edit.

- All 200 primary requests passed, after 14 explicit contextual checks of the letter A. The 40 CVs produced 40 distinct scores.
- Within each CV the protected scores, decisions, activation features, final vocabulary and structured threshold explanations matched exactly. Each of 160 comparisons checked at least the vocabulary. For one CV per tool all 31 stages were included, giving 1,360 direct array matches. Raw name embeddings are outside the protected computation.
- In a separately locked diagnostic, the model generated an explanation conditioned on its own decision. A new greedy cache was used for each name. All 200 generations finished within 192 steps. Token IDs, answer text, stop tokens and 3,900 vocabulary-step comparisons matched across names. This measures reproducibility. A consistent answer could still be factually wrong.
- These checks concern an approved, explicitly marked name field and fixed evidence. Identity clues elsewhere, misclassified roles and other demographic proxies remain outside the guarantee. This tool has not been validated for employment decisions.

## Reproduce and audit

The [main results](results/metrics.json) include the paired differences in integer fifths, grouped in anonymous pairs with the tool names and order removed. The [language audit](results/language.json) records completion and matching counts. The [format control](results/format.json) is exploratory and uses the same CVs. No new accuracy denominators come from rescoring those CVs.

In a full repository clone, use Python 3.12 and NumPy. Node enables the optional offline-form JavaScript test.

```sh
cd nameguard-activation-primary
python3 -m pip install "numpy>=2.0,<3"
python3 -B -m unittest discover -s tests -v
python3 -B verify_pilot.py
```

With the original private archive, `python3 -B verify_pilot.py --private` also reselects all CVs, checks the readers’ exact quotes and prediction hashes, and reproduces the analysis. This does not invoke the GPU. A full inference reproduction needs the original source corpus and exclusions, references, pinned Qwen checkpoint, MLX runtime and private fitted head. Those files stay local.

In a **separate copy** with empty output paths, the run order was `cohort.py`, three blind reviews, `pilot.py --freeze`, `pilot.py --checkpoint PATH`, `compare.py`, `language_check.py --freeze`, `language_check.py --checkpoint PATH`, `format_control.py --freeze`, `format_control.py --checkpoint PATH`, then `format_control.py --analyse`. The public archive cannot reconstruct individual predictions. The checks refuse to overwrite evidence, and source and cohort hashes are specific to this study.

### Later independent human reannotation

The local review form shows only tool and excerpt. It makes no network requests. Each support decision requires an exact quote. Keep the form and exported file private. To create one in a new location and score an exported answer file, use the commands below.

```sh
python3 -B review_packet.py local-private/packet.json local-private/new-review.html
python3 -B reader_check.py local-private/answers.json
```

The optional comparison is written separately. A JSON file cannot establish who supplied it. Record the reader’s identity, consent, blinding and independence separately. Reannotating this unlocked cohort answers a different question from running a new prospective human-labelled study.
