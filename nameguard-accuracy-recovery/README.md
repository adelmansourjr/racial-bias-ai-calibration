# Can a name-invariant scorer recover the lost accuracy?

[Preprint](../nameguard-paper/nameguard-preprint.pdf) · [Protocol](PROTOCOL.md) · [Evaluation](evaluate.py) · [Aggregates](results/) · [Scoring service](recovery_service.py)

**Question.** Does this excerpt say the applicant personally used a particular tool at work, in a project or in hands-on experience? A bare skill list or an ambiguous mention goes to review. A positive answer concerns the text alone. It cannot establish a person's actual competence.

## Result on 160 fresh CV excerpts

The original comparison dropped from 76.0% to 70.6%. We reran native Qwen on the new cohort. The new native reference was 79.1%. The primary hybrid reached 84.4% and the strongest secondary readout reached 88.8%. All planned protected scores and structured hybrid explanations agreed exactly across names. Every CV had a different protected score.

| Scoring path | Correct | Accuracy | Sensitivity | Specificity | CVs with a decision change across names |
|---|---:|---:|---:|---:|---:|
| Refer every case | 117/160 | 73.1% | 0.0% | 100% | 0 by construction |
| Native Qwen A/B | 633/800 | 79.1% | 54.4% | 88.2% | 30 |
| Original protected A/B | 122/160 | 76.3% | 67.4% | 79.5% | 0 |
| Protected margin above 0.5 | 125/160 | 78.1% | 41.9% | 91.5% | 0 |
| Phrase rule | 127/160 | 79.4% | 41.9% | 93.2% | 0 by construction |
| Protected block 24 | 141/160 | 88.1% | 76.7% | 92.3% | 0 |
| Both blocks on ordinary named states | 705/800 | 88.1% | 74.9% | 93.0% | 9 |
| **Protected blocks 12 and 24 alone** | **142/160** | **88.8%** | **76.7%** | **93.2%** | **0** |
| Hybrid on ordinary named states | 673/800 | 84.1% | 66.0% | 90.8% | 3 |
| **Protected hybrid, primary** | **135/160** | **84.4%** | **67.4%** | **90.6%** | **0** |

**Primary comparison.** The hybrid gained 5.25 percentage points against native A/B. The paired 95% bootstrap interval was −1.50 to +11.88 points, so the advantage is uncertain. It made 11 false confirmations and missed 14 documented uses. Of 40 confirmations, 26 had a matching phrase and 14 came from the head alone. The hybrid beat the native sample average against each of the three individual readers. Its point advantage remained positive when dropping any one tool.

**Secondary comparison.** With a 0.5 cutoff and no phrase override, the protected activation readout gained 9.63 points over native A/B (paired 95% interval +3.63 to +15.50). It made eight false confirmations and ten misses. It corrected 12 hybrid errors but introduced five others. On the four previously unseen target tools it agreed on 56/64 excerpts, versus 245/320 native responses. SQL remained weak at 10/16 against 61/80 native responses. The strongest secondary result should be tested again as the primary endpoint on a separately human-labelled sample.

**What made the difference?** Transferring the exact same learned weights to ordinary named states yielded 88.1%. The paired difference for protected minus ordinary states was +0.63 points (exploratory 95% interval −0.38 to +1.75). Ordinary readout scores varied on 160/160 CVs, even though the decisions varied on only nine. The trained readout accounts for most of the predictive improvement. The contribution of activation routing is the exact within-document equality.

**Conformance.** 840/840 requests were scored after explicit review of 61 homonyms in 42 requests. Every one of 680 comparisons checked the protected features, full vocabulary, scores and independently rendered hybrid reports. Twenty diagnostic CVs received seven names each and full array checks at 31 stages. In total, all 4,280 direct array comparisons matched. The native implementation matched a direct unmodified forward pass on 140 diagnostics. Free-text explanations conditioned on the hybrid decision matched through 2,880 vocabulary-step checks, including identical stopping behaviour. At the original 48-token cap 19 of 20 groups completed. One group was truncated identically in every variant. In a [separate longer rerun](results/extended.json), all seven variants reproduced the 48-token prefix, then stopped identically at step 57. Free-form explanations were checked for equality only, without a correctness rating.

**Service replay.** One further synthetic full name per CV, 160 distinct combinations in shuffled order, was run through the operator interface. All [160 responses](results/service.json) matched the archived hybrid reports and the standalone threshold reasons reconstructed from the protected scores. This test adds names to the same 160 CVs. It does not increase the accuracy sample size.

**Sensitivity.** A supplemental analysis held unanimous labels fixed. Across all 256 ways to settle the eight disagreements, the hybrid gained 5.25 to 9.00 points. If unanimous labels may also be wrong, as few as five strategically chosen label reversals could erase that hybrid advantage. Another exploratory check split the two tails of 5% across the six reported paired contrasts. The activation-only advantage over native A/B retained positive empirical bootstrap endpoints (+1.63 to +17.75 points). This interval does not address all model-development choices.

[Main metrics and paired counts](results/metrics.json) · [Exact bootstrap replay](results/exact.json) · [Reference sensitivity](results/sensitivity.json) · [Component comparisons](results/diagnostics.json)

## What failed in the first experiment

The [five-name replication](../nameguard-boundary-repair/README.md) produced 452 agreements in 595 named native responses (76.0%) and 84 agreements in 119 protected responses (70.6%). The questions and reference labels were identical across names. Protected scores were stable, yet the unmodified decision rule missed 17 documented uses and accepted 18 ambiguous or unsupported ones.

We reproduced both archived protected logits for every old CV. Moving the raw A/B threshold from zero to 0.5 reduced false supports from 18 to 5 but increased misses from 17 to 21. This motivated a readout of the underlying evidence. The earlier 119 excerpts and an additional 12 became development data. Layer choice, pooling, regularisation and thresholds were explored on these records. Holding one tool out at a time, the selected combination agreed on 111 of the old 119 and 123 of all 131. These are exploratory comparisons. Some cases previously informed source-rule development.

## Inside the scorer

1. The operator fixes a tool, a reviewed identity span and an approved excerpt. The **entire named prompt** is tokenised and embedded by frozen 4-bit Qwen2.5-1.5B-Instruct. The [embedding repair](../nameguard-boundary-repair/repair.py) gathers approved evidence in logical order before block one. It restores mixed-boundary tokens from the same embedding table. The raw input still contains the name.
2. Average protected token states separately after blocks 12 and 24. Include all active positions, including the instructions. Normalise each 1,536-element mean to unit length and concatenate them. Fit one linear ridge head with an intercept to the 131 development labels. No LoRA or QLoRA was trained. The Qwen checkpoint was frozen throughout.
3. Let the centred feature matrix be A and the centred target be b. Set λ to the sum of squared entries of A divided by 131. Solve (AAᵀ + λI)u = b and use w = Aᵀu. The score is the mean training label plus the centred new vector dotted with w. This 131-dimensional solve gives the ridge solution in 3,072 dimensions. The service rejects zero-norm or non-finite features. The score is **not a probability**.
4. Return support if a [fixed source rule](../nameguard-real-evidence/evidence_v3.py) finds a qualifying phrase with verified offsets or the score exceeds 0.65. Otherwise request review. The structured explanation identifies the branch, includes the score and supplies a verbatim quote only if one was found. A score-only positive explicitly discloses the absence of a confirming phrase. Human review remains necessary.

Two requests with identical approved token IDs activate the same rows in the same order. Fixed positions, masks, parameters and deterministic execution carry equality through all blocks. The readout is a deterministic function of those states. The rule reads the same approved excerpt, so both branches and the serialised explanation agree. The converse is false. Two identical decisions can hide different scores. The transfer control tests that distinction directly.

## How the fresh test works

- We used a local copy of the [public résumé corpus](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset). The sampler excluded 469 prior or reserved records using recoverable identifiers. It blocked matching normalised document prefixes and ten-word sequences shared with excluded source documents or already selected excerpts. It selected one excerpt per new record. Prior exposure in model pretraining cannot be excluded.
- The unit is a CV. There are eight examples with a nearby activity cue and eight without for each of ten tools. A cue affects sampling only. Four target tools were absent from training labels. All selected excerpts mention the tool. This enriched sample cannot estimate average hiring performance.
- Three AI readers in separate contexts saw the same shuffled excerpts under the [documentary rubric](../nameguard-real-evidence/PROTOCOL.md), without model predictions. Positive votes required exact quotes containing the target tool. We checked every quote and kept disagreements. The vote histogram for 0, 1, 2 or 3 positive votes was 111, 6, 2 and 41. There were 43 majority positives and 117 review labels. Agreement between pairs was 96.7%. The readers can share systematic errors. No independent human panel has validated these labels.
- All CVs crossed five names in shuffled order. The first shuffled CV in each of 20 tool-by-cue cells also crossed two further names and a separate greedy explanation prompt. Those two extra names have no weight in the main accuracy comparison. Literal collisions in the CVs and template were reviewed in context. The two fixture credentials simulate approval on a single machine.
- The protocol and fitted weights were fixed locally before scoring. [The run plan](results/plan.json) records hashes of the executed inputs, code and reader files. This was not externally preregistered. The reporting code has separate hashes. Additional label, exact-bootstrap and service diagnostics are supplementary.
- For each CV subtract the fraction of correct native responses from the indicator of a correct protected decision. Average those 160 differences. Resample CVs with replacement within each stratum, keeping the five names together. The primary 95% interval uses 20,000 percentile bootstrap replicates. A non-significant difference alone cannot demonstrate equivalence. Secondary comparisons are descriptive and unadjusted for multiplicity.
- [Exact replay](exact.py) also enumerates the empirical bootstrap distribution by integer convolution. In each cell the polynomial coefficient at exponent d counts records with a correctness difference of d fifths. Raise each polynomial to the eighth power and multiply across the 20 cells. Divide coefficients by 8^160 and exponents by 800. This removes simulation error in the empirical quantiles, without guaranteeing population coverage.

## Run the checks

From a full repository clone, use Python 3.12. These checks use the public aggregates, without CV text, MLX, weights or a GPU.

```sh
cd nameguard-accuracy-recovery
python3 -m pip install "numpy>=2.0,<3"
python3 -B -m unittest discover -s tests -v
python3 -B verify.py
```

The verifier checks frozen file hashes, confusion tables, within-CV comparisons, both interval calculations and label sensitivity. The tests include a forced two-document interleaving. The service captures features before releasing the shared inference lock. It also rejects changed evidence, altered approvals, a changed head, invalid features and requests made after shutdown.

### Full local replication

Full replay requires the original local CV archive, source-exclusion manifests, three annotation files, fitted head and the [pinned local model](../nameguard-peer-review/README.md). The archive, applicant-level reports, fitted weights and reader quotes stay private. The public distribution supports arithmetic verification and source inspection. It cannot independently regenerate these labels or the inference trace.

```sh
# Run inside nameguard-accuracy-recovery with the original private archive.
python3 -B training_audit.py
python3 -B verify.py --private
python3 -B demo.py --checkpoint ../nameguard-peer-review/local-private/reconstructed-qwen-4bit-v2
```

For a new study use a separate working copy with empty output paths. The writing commands refuse to overwrite archived outputs. Keep the source files of earlier studies and their private archives available. Run the following in sequence, with the appropriate checkpoint directory in CHECKPOINT.

```sh
mkdir -p local-private results
python3 -B develop.py --checkpoint "$CHECKPOINT"
python3 -B fit_readout.py
python3 -B select_fresh.py
# Review every identity match and annotate packet.json independently before inference.
# Each reader file maps a case ID to a verbatim support quote or an empty string.
python3 -B evaluate.py --checkpoint "$CHECKPOINT"
cp local-private/evaluation/plan.json results/plan.json
python3 -B analyze.py
python3 -B exact.py
python3 -B sensitivity.py
python3 -B diagnostics.py
python3 -B service_replay.py --checkpoint "$CHECKPOINT"
python3 -B extend_generation.py --checkpoint "$CHECKPOINT"
python3 -B verify.py --private
```

The sampler is deterministic. A true new evaluation must add the present records to the exclusions, use new seed material, audit all homonyms and freeze a new protocol. The archived verification counts refer only to this cohort.

### Using the service

The trusted host calls `recovery_service.open_scorer(checkpoint, keys, anchor, tool, excerpt)` with approved roles and the fitted head. Supply only an authenticated named document to `assess(wire)`. It returns the primary hybrid report in UTF-8 JSON bytes. Use `assess_activation(wire)` for the 88.8% secondary policy. That report explains the threshold decision only. It does not claim to supply a supporting quote. Use `assess_both(wire)` for both on the same protected forward pass. Use `verify_close()` on shutdown. The [synthetic demo](demo.py) illustrates the interface and stale-approval checks with fixture keys. In an actual deployment fixture keys are inappropriate. A different CV requires a fresh anchor. No fallback calls the unprotected model when validation fails.

**Scope.** This is an experiment about an explicitly marked name field in a controlled prompt. It does not find every alias in raw text or remove signals carried by places, languages, employers or other proxies. It cannot certify demographic parity, label validity, applicant suitability or safety in deployment. Retain a review and correction pathway.
