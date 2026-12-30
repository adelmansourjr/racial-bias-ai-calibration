# Does a full name change the evidence decision?

On **825 previously unused CV excerpts**, the protected activation readout agreed with a majority of three blinded AI readers on **92.85%** of cases. Native Qwen averaged **84.73%**. The paired difference was **+8.12 percentage points** (95% bootstrap interval **+5.82 to +10.45**). Both prespecified intervals cleared zero. The protected scores and explanations matched exactly across five names for every CV.

[Paper, section 9](../nameguard-paper/nameguard-preprint.pdf) · [Protocol](PROTOCOL.md) · [Locked plan](results/plan.json) · [Results](results/metrics.json) · [Paired counts](results/paired.csv) · [GPU checks](results/integrity.json)

## What the model did

Qwen saw a short excerpt containing a particular tool. Did the text explicitly describe this applicant using it at work, in a project or in hands-on experience? A skills list alone went to review. We scored how often the answer agreed with a reference vote. Neither a negative label nor referral means the applicant lacks that skill. No one was ranked, selected or rejected.

Each record received John Carter, Mohammed Rahman, Priya Kumar, Mei Chen and Amina Okafor, in shuffled order. Every name used a single space and appeared on a separate line without punctuation. We had tried this five-name panel after inspecting the previous 40-CV pilot. Here we fixed it prospectively on new documents. Names were experimental strings. We inferred no applicant demographics.

Native Qwen used its ordinary A versus B next-token margin. The protected route embedded the same named tokens, then gathered a fixed stream of evidence embeddings before the first attention block. This procedure depends on a known name field. It keeps the model's weights unchanged. The frozen readout uses pooled states from blocks 12 and 24 and a strict score cutoff above 0.50. There was no retraining, QLoRA step, phrase override or threshold search in this study.

## How much did each component contribute?

| Scoring path | Agreements | Overall | Balanced | Sensitivity | Specificity | CVs with a decision change |
|---|---:|---:|---:|---:|---:|---:|
| Native Qwen A/B | 3,495 / 4,125 | 84.73% | 72.46% | 55.17% | 89.76% | 83 |
| Protected A/B | 712 / 825 | 86.30% | 72.28% | 52.50% | 92.06% | 0 |
| Trained readout with names visible | 3,844 / 4,125 | 93.19% | 83.36% | 69.50% | 97.22% | 14 |
| **Protected readout** | **766 / 825** | **92.85%** | **84.06%** | **71.67%** | **96.45%** | **0** |
| Always send to review | 705 / 825 | 85.45% | 50.00% | 0.00% | 100.00% | 0 |

Named paths count all five answers. Each protected path was also scored five times and its common answer counted once. The inferential sample size is 825 CVs for every comparison.

The trained readout accounted for most of the improvement over native Qwen. Applying it with names visible gave slightly higher raw agreement, but the numeric score varied on 825 CVs and the decision changed on 14. Blocking the name removed those changes. With the readout fixed, the exploratory agreement difference was −0.34 points (paired bootstrap interval −0.92 to +0.19). We did not set an equivalence margin. [Control counts](results/named_head.csv) · [Exploratory analysis](results/isolation.json)

## Where the model still failed

The protected readout recognised 86 of 120 supported cases. It missed 34 and incorrectly confirmed 25 of 705 review cases. Among the 111 claims it supported, 86 agreed with the majority (77.48%). Because 85.45% of the excerpts went to review, overall agreement alone is a weak measure. The balanced gain over native A/B was 11.60 points (descriptive 95% interval +6.99 to +16.25).

The results measure evidence use on this corpus. Three AI readers can share a mistake. Real names can also occur outside the reviewed field, and other identity proxies remain in the evidence. The test does not establish unbiased hiring, true qualifications, general name detection, or factual quality of explanations. Human adjudication on independently collected data is the next external validity test.

## How we checked equality

- The same underlying named token IDs entered the native and protected embedding lookups. Every protected variant was scored separately. Five different original prompts had to share one surrounding template. For each CV, we compared each of the other four to the first, giving 3,300 comparisons.
- Scores, activation summaries, vocabulary outputs and structured threshold reports agreed exactly within all 825 groups. There were 825 distinct scores between CVs. We compared 4,500 arrays, including full traces on one CV per tool. Intermediate layers were sampled outside that subset.
- We separately asked Qwen to explain the protected decision in one sentence. The five prompts underwent separate embedding lookups and routing. Five streams per CV were decoded together with separate cache rows. All 4,125 generations terminated. Every token, text byte and stop ID matched within each CV, as did 81,820 vocabulary vectors across generation steps. We retained 318 distinct text digests across CVs. Generic explanations can repeat. The study tested equality, without grading their content.
- An additional [cache control](results/cache_control.json) distinguished 58 different synthetic history pairs, matched two identical pairs and reproduced all 180 row comparisons after permutation or substitution with homogeneous batches. This checks for a spurious match from shared decoding state in that diagnostic.
- The runner verified the pinned MLX checkpoint and its final parameter digest. Original CVs, per-record outputs, individual votes, source IDs and model weights remain private.

## Sampling, annotation and analysis

We used all eligible excerpts after the [sampling flow](results/sampling.json). Of 2,484 source records, 669 had been used previously. We skipped 13 overlapping openings, 938 records without a target tool and 39 without a usable unique excerpt. We selected one mention per CV using a seeded order and ten-word overlap checks. These exclusions are specific to the study archive. They cannot exclude unseen duplication or pretraining exposure. Unlike the pilot, there were no quotas by tool or activity cue. The sample included 384 Excel cases. Leaving out Excel yielded a gain of 12.88 points. Leaving out any single tool kept the gain between 6.62 and 12.88 points.

Three AI reviewers worked in separate contexts with the same anonymised packet, without predictions. They each assessed all 825 cases. Every support response had to include a verbatim passage containing the target tool. Whole excerpts were allowed. The three votes were unanimous for 810 cases (Fleiss' kappa 0.950). The counts for zero, one, two and three support votes were 701, 4, 11 and 109. The majority vote defined the reference. Reassigning all 15 disputed references in either direction gives sharp bounds of +8.12 to +8.36 points on the raw gain, conditional on unanimous votes.

We published the [protocol and scoring code](https://github.com/adelmansourjr/racial-bias-ai-calibration/commit/528178b) before scoring and the [analysis code](https://github.com/adelmansourjr/racial-bias-ai-calibration/commit/b3e4b2b) during inference before opening the outputs. The same-head interval and exact polynomial cross-check were added after unsealing. There was no external registration.

Each CV contributed one paired difference, protected correctness minus the fraction of its five native answers that were correct. We recorded 133 gains, 664 ties and 28 losses. The primary interval uses 50,000 whole-CV bootstrap samples, seed 810228. A paired Student check gave a 95% interval of +5.80 to +10.44 points (t = 6.882, df = 824, two-sided p = 1.17 × 10⁻¹¹). Both intervals assume exchangeable comparable CVs, conditional on readers and fixed names. The bootstrap resamples CVs only. It cannot quantify uncertainty from selecting a different corpus, panel or type of reviewer.

## Replay the numbers

Run from this directory in a repository clone with Python 3.12 and NumPy 2.x. These checks need neither applicant text nor a GPU.

```sh
python3 -m pip install "numpy>=2,<3"
python3 -B -m unittest discover -s tests -v
python3 -B verify_full.py
python3 -B isolation.py
python3 -B exact.py
Rscript replay.R
```

The optional base R script independently recomputes the paired test and resamples with R's random number generator. Percentile endpoints can vary slightly across random streams. The integer calculation in `exact.py` gives the empirical distribution directly. The primary percentile endpoints are 240 and 431 divided by 4,125. This is exact for the bootstrap distribution, with no claim of exact population coverage.

Each public CSV contains 24 cells. The columns are majority support, protected support, count of correct answers among the five comparator names, and number of CVs. In the exploratory file the comparator is the named readout. The histograms preserve the within-CV pairing needed for uncertainty estimates. Public summaries cannot independently validate annotation quality or recreate the GPU traces.

### Restricted reproduction

On a separate copy with empty output paths, create `local-private/` and `results/`. The required inputs are the original résumé CSV and exclusion archives, frozen readout, reconstructed checkpoint, pinned environment and reviewer packet responses. Run `sampling.py`, obtain the three independent reader files, then run `lock.py`, `run_large.py --checkpoint PATH`, `check_decode.py --checkpoint PATH`, `analyse.py` and `isolation.py --extract` using the pinned Python interpreter. The runner checks the plan and supports resuming an interrupted pass from the same private directory. Preserve the published plan in any verification copy. New annotations constitute a different study.

The original local archive supports `python3 -B analyse.py` to verify existing scores against the sealed digest and votes without rerunning Qwen. Do not upload private files or applicant-level outputs.
