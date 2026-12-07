# Evaluation and audits

This document explains how every number in the project was produced and checked. It covers the data, the unit of analysis, the metrics, the statistics, the external checks, the audits of my own pipeline, calibration, operating points, subgroups, an independent risk-of-bias assessment, and where the results sit in the literature.

The rule behind all of it is simple. A number is reported only if it was measured, and a claim is only as strong as the test that could have refuted it.

## Contents

- [Data](#data)
- [The unit of analysis](#the-unit-of-analysis)
- [Metrics](#metrics)
- [Paired comparisons](#paired-comparisons)
- [External validation](#external-validation)
- [Hard gates](#hard-gates)
- [Auditing my own pipeline](#auditing-my-own-pipeline)
- [Calibration](#calibration)
- [Operating points](#operating-points)
- [Subgroups](#subgroups)
- [Independent assessment: PROBAST+AI](#independent-assessment-probastai)
- [Where the results sit against published work](#where-the-results-sit-against-published-work)
- [A note on figures](#a-note-on-figures)

---

## Data

Six datasets were used, each in one role. ISIC 2024 and PAD-UFES-20 were never merged, because their features and populations differ.

| Dataset | Role | Size | Notes |
|---|---|---|---|
| ISIC 2024 (SLICE-3D) | Stage 1 training and cross-validation | 401,059 lesions, 1,042 patients, 393 malignant (0.098%) | 15 mm crops from 3D total-body photography; 35 device measurements per lesion |
| ISIC 2024 hidden test | Stage 1 external test | 370,704 lesions, 342 malignant | scored by Kaggle; one submission per arm |
| PAD-UFES-20 | first-phase development; phone threshold transfer | 2,298 phone photographs, 1,373 patients, 47.4% malignant | six diagnoses, 52 melanomas |
| Public dermoscopy archives (ISIC 2019, ISIC 2020, SLATMD) | Stage 2 training and cross-validation | about 60,000 images, 5,479 melanomas | duplicate groups cleaned before splitting |
| DERM12345 | Stage 2 external test | 12,345 images, 1,627 patients, 400 melanomas (3.24%) | four Turkish institutions, 2008–2021, malignant cases biopsy-confirmed |
| Derm7pt | Stage 2 external test; paired modality test | 872 dermoscopic and 837 clinical images; 834 lesions with both | a collection of selected difficult cases |

The ISIC 2024 crops are close to phone quality by design. The dataset paper describes their optical resolution as comparable to smartphone images, which is why a device-free model can be trained on them at all.

---

## The unit of analysis

Patients, not lesions, are the unit of every split, bootstrap and subgroup interval. The reason is the data's structure: about 385 lesions per patient in ISIC 2024, all sharing one patient's skin, age, camera and session.

- **Splits.** `StratifiedGroupKFold`, 5 folds, seed 42, grouped by patient ID.
- **Shared folds.** Every arm uses the same folds, so every comparison between arms is paired.
- **Out-of-fold predictions.** Each lesion is scored by the fold model that never saw it. All metrics are computed on these predictions.
- **Bootstrap.** 2,000 resamples of patients, not lesions.

---

## Metrics

The headline metric is pAUC above 80% sensitivity, and the reasons are recorded in [decision D1](decisions.md#d1-the-headline-metric-is-pauc-above-80-sensitivity).

| Metric | Range | Role |
|---|---|---|
| pAUC@80 | random ≈ 0.02, perfect = 0.20 | headline; the ISIC 2024 leaderboard metric |
| pAUC@88 | perfect = 0.12 | stricter variant, reported for newer runs |
| ROC-AUC | 0.5 to 1 | reported alongside every result |

**Threshold-dependent metrics exist only at an operating point.** Sensitivity, specificity, precision, F1 and accuracy have no single value for a model. Each belongs to a threshold, so they are reported per operating point.

<p align="center">
  <img src="../assets/operating-point-metrics.png" width="880" alt="Sensitivity, specificity, precision, NPV, F1 and the share flagged at five operating points, for both stages">
</p>

Two readings of this figure matter.

1. **Accuracy is meaningless at this prevalence.** A model that calls everything benign scores 0.999 accuracy on Stage 1's data and 0.968 on Stage 2's. Our Stage 1 model scores 0.5711 at its 99% sensitivity point, far below that useless baseline, because it deliberately flags 43% of lesions.
2. **Precision cannot be compared across the stages.** Precision depends on prevalence: 0.098% for Stage 1 and 3.24% for Stage 2, a 33-fold difference. Stage 2's higher precision reflects its population, not a better model. Handing Stage 2 an enriched slice is the point of the two-stage design.

**A decision curve gives an independent view.** Net benefit was computed with calibrated probabilities, each arm with its own cross-fitted calibrator.

| Threshold probability | Arm A | Device tabular | Device-free tabular | Review everything |
|---|---|---|---|---|
| 0.1% | 0.000748 | 0.000724 | 0.000524 | −0.000020 |
| 0.5% | 0.000500 | 0.000469 | 0.000209 | −0.004040 |
| 1.0% | 0.000409 | 0.000351 | 0.000108 | −0.009111 |

The model beats "review everything" at every threshold, and at this prevalence that strategy has negative net benefit. At a 0.5% threshold, compared with reviewing everything, the model avoids 904 unnecessary reviews per 1,000 lesions. Against the device tabular baseline, arm A's advantage is shown at the 1% and 2% thresholds and not shown at 0.1% and 0.5%. The metric-dependence of that comparison repeats here, as it did with pAUC@88.

---

## Paired comparisons

When two models are scored on the same lesions, the question is whether their *difference* is real, and only the difference's own interval answers it.

**The method.** Each bootstrap resample draws patients with replacement. Both models are rescored on that same resample, and the difference is recorded. The 2.5th and 97.5th percentiles of the 2,000 differences form the interval.

**The mistake that made this a rule.** Early in the project, two marginal intervals overlapped, and I read that as "no difference". That was the wrong test. Overlapping marginal intervals do not show that a paired difference is zero. Recomputed as a paired difference, morphometry's contribution was +0.0037 [+0.0008, +0.0070], and it was positive in 99.3% of resamples. The contribution I had dismissed was real, though small.

The main comparisons of Stage 1:

| Comparison (pAUC@80) | Difference | 95% interval | Reading |
|---|---|---|---|
| Device, on top of the image (B − A) | −0.0003 | [−0.0054, +0.0040] | narrow null: any effect is below 0.005 |
| Device, without the image | +0.0438 | [+0.0299, +0.0566] | real signal |
| Image, without the device | +0.0553 | [+0.0419, +0.0686] | real signal |
| Image, on top of the device | +0.0111 | [+0.0001, +0.0231] | real, barely |
| Arm A against device tabular baseline | +0.0114 | [+0.0003, +0.0244] | real at pAUC@80; not at pAUC@88 |
| Diameter, on top of the image | +0.0198 | [+0.0112, +0.0285] | real |
| Fine-tuning (C − A) | −0.0399 | [−0.0559, −0.0252] | fine-tuning lost |

The headline null holds on the other two metrics: pAUC@88 [−0.0058, +0.0026] and ROC-AUC [−0.0042, +0.0060].

---

## External validation

Three external checks were run. Each one used data that played no part in any modelling decision.

### Stage 1: the ISIC 2024 hidden test

Arms A and B were each submitted once to the ISIC 2024 late leaderboard. The hidden test set has 370,704 lesions and 342 malignant ones.

| Arm | My cross-validation | Kaggle public | Kaggle private |
|---|---|---|---|
| A: device-free | 0.1630 | 0.16359 | 0.15142 |
| B: with device | 0.1628 | 0.16712 | 0.15525 |
| B − A | −0.0003 | +0.00353 | +0.00383 |

- **One submission each, on purpose.** Tuning against the leaderboard would have made "the cross-validation is not optimistic" impossible to claim.
- **The cross-validation is not optimistic.** On the public split, arm A's gap to cross-validation is 0.0006.
- **The device's contribution falls inside the reported interval.** +0.00383 sits near the top of [−0.0054, +0.0040], but inside it. That is why the claim reads "less than 0.005" rather than "zero".
- **The Kaggle numbers are noisy.** The same predictions score 0.01217 apart on the public and private splits. That gap is three times the B − A difference. The Kaggle difference itself has no interval, because lesion-level test data is not available.
- **A shortcut surfaced at submission time.** Arm B's first submission failed. One of its 33 device columns, `tbp_lv_dnn_lesion_confidence`, was missing from the test metadata. It turned out to be the confidence score of the device's own neural network: another model's prediction used as a feature. Arm B was scored with that column empty and still edged out arm A, within the noise band above. The column was added to the shortcut inventory.

### Stage 2: DERM12345

DERM12345 is an independent dermoscopy cohort: 12,345 images from four Turkish institutions, collected between 2008 and 2021, with every malignant case biopsy-confirmed. A hard gate measured its overlap with the training pool at zero.

| Set | n | ROC-AUC |
|---|---|---|
| cross-validation | 60,000 | 0.9308 [0.9238, 0.9362] |
| **DERM12345 (external)** | 12,345 | **0.9512 [0.9238, 0.9720]** |
| Derm7pt, dermoscopic (external) | 872 | 0.8646 |
| Derm7pt, clinical photograph | 837 | 0.7296 |

The cross-validated 0.9308 lies inside DERM12345's interval. So "the external score is higher" cannot be claimed. The defensible statement is narrower: **there is no drop, and the model transfers.**

<p align="center">
  <img src="../assets/stage2-external-cohort.png" width="820" alt="On DERM12345, Stage 2 gives the lowest risk rating to 4 of 400 melanomas">
</p>

At the operating point the service uses, Stage 2 gives the lowest rating to 4 of 400 melanomas and flags 54.8% of images. At 95% sensitivity it flags 33.1%. These operating points were chosen and measured on the same cohort, so they may be somewhat optimistic.

### The paired modality test: Derm7pt

Derm7pt photographs the same lesions twice, once with a clinical camera and once with a dermatoscope. On the 834 lesions with both, Stage 2 scores the dermoscopic image higher by **+0.1354 ROC-AUC [+0.0982, +0.1716]**. Patients and prevalence are identical, and only the camera changes, so this difference measures the dermatoscope itself. It is the evidence behind the two-stage design ([D6](decisions.md#d6-two-stages-with-different-positive-classes)).

---

## Hard gates

Some measurements are protected by assertions that stop the pipeline instead of letting it continue quietly. Each gate exists because the failure it prevents would produce a plausible, wrong number.

| Gate | What it verifies |
|---|---|
| Fold alignment | fold and label agreement across the out-of-fold files of different arms (1.000) |
| Kaggle package | regenerated predictions match the recorded ones (Spearman ρ = 1.00000) |
| Data integrity | two independent read paths, row-aligned arrays and an ID-joined table, give the same ROC-AUC (0.9536) |
| Embedding equality | a re-computed clean embedding equals the stored one; ROC-AUC difference 0.0000 |
| ONNX equality | ONNX and PyTorch outputs are identical (difference 0.0000) |
| Calibrator monotonicity | the deployed calibrator leaves every operating point unchanged |
| Duplicate cleaning | after cleaning, no image belongs to more than one patient |
| External overlap | DERM12345 shares no image with the Stage 2 training pool |

**Two gates caught real errors.**

1. **The embedding gate.** The first version of the robustness script called the backbone's default forward pass. The training notebook had extracted features with the feature path and averaged the tokens. Without the gate, the "clean" variant would not have reproduced the stored embeddings, and the robustness comparison would have measured two different things.
2. **The calibrator gate.** It expected cross-fitted Platt scaling to preserve the ranking, and it returned False. The gate was right; the expectation was wrong ([D8](decisions.md#d8-separate-calibrators-for-evaluation-and-deployment)).

---

## Auditing my own pipeline

I found four problems in my own work, and each one would have produced a convincing number. They are listed in the order they were found.

**First: a form leak.** In PAD-UFES-20, whether a patient's questionnaire was complete predicted malignancy by itself with pAUC 0.1448, more than the image model's 0.125. The cause was collection, not biology. Of 1,089 malignant lesions, 1,085 (99.6%) had a complete form; of 808 lesions without one, only 4 were malignant. The fix was two cohorts. The headline uses cohort A, six questionnaire fields that every record has.

**Second: shortcuts.** Two columns predicted malignancy without describing the lesion.

| Column | What it is | Malignancy rate spread |
|---|---|---|
| `attribution` | the contributing centre | 7.8× (Basel 0.020% to Queensland 0.156%) |
| `tbp_tile_type` | the capture mode | 2.5× ("3D: white" 0.170% against "3D: XP" 0.069%) |

Both were excluded from every model. The device's own network confidence, found at Kaggle submission time, joined the list later.

**Third: an integrity fault.** In the first fusion run, the morphometry layer looked useless: pAUC 0.0211, close to random. Before reporting that, I looked at its out-of-fold predictions. They held only 416 unique values across 2,298 rows. Segmentation had covered only 416 images, and the rest were fill. After completing segmentation, the layer scored 0.0674, and every other row of the results table stayed the same, which showed the fault was isolated. The rule that came out of it: before reporting "this adds nothing", check that it was actually measured.

**Fourth: label columns.** ISIC 2024's diagnosis fields (`iddx_*`) and melanoma pathology fields (`mel_thick_mm`, `mel_mitotic_index`) describe the answer itself. PAD-UFES-20's biopsy flag does the same. All were excluded from the start.

### A shortcut removed from the feature list did not disappear

Capture mode was never given to any model. It resurfaced anyway, in four places.

| Where | What was seen |
|---|---|
| ranking | XP 0.9390 [0.9180, 0.9548] against white 0.9674 [0.9552, 0.9772]; the intervals do not overlap |
| calibration | risk on "3D: white" images understated 1.28-fold |
| thresholds | at a 90% target, XP 0.8477 [0.7947, 0.8992] against white 0.9541 [0.9214, 0.9836] |
| all three arms | the gap appears in arms A, B and C |

So capture mode leaks through the image itself. This is the same family as the form leak: removing a shortcut from the feature list does not stop the model from learning it through another channel. That the source is the image is an interpretation. A probe model trained to predict capture mode would test it, and it was not run.

---

## Calibration

Calibration was checked separately from ranking, because a model can order lesions well and still state wrong probabilities.

**The usual summary scores do not work here.** A model that gives every lesion the base rate gets a Brier score of p(1 − p) = 0.000979. Ours gets 0.000956, an improvement of 2%. Reporting that as "good calibration" would be misleading, and so would a small ECE, for the same reason.

**The raw probabilities were unusable.** In every bin, the model's probability sat 10 to 50 times below the observed rate. In the riskiest bin it said 0.08%, while the observed rate was 0.85%. Overall it under-predicted prevalence 11.4-fold. The cause is training without class weights at 0.098% prevalence. Ranking was unaffected (ROC-AUC 0.954).

**The fix and its checks** are recorded in [D7](decisions.md#d7-platt-scaling-over-isotonic-regression) and [D8](decisions.md#d8-separate-calibrators-for-evaluation-and-deployment). In short: Platt scaling brought the slope from 0.7788 [0.7447, 0.8103] to 0.9816 [0.9565, 1.0114]; isotonic regression calibrated slightly better but damaged ranking; and the cross-fitted and deployed calibrators are kept apart.

**Calibration fails on the same axes as ranking.** One global calibrator works in four body sites (observed-to-predicted ratio 0.95 to 1.02). It fails in two places that the subgroup audit had already flagged.

- **Head and neck:** risk understated 1.61-fold (predicted 0.00403 against observed 0.00648; slope 0.827).
- **"3D: white" images:** risk understated 1.28-fold.

---

## Operating points

The clinical question is not "how many lesions should we look at" but "how many cancers are we willing to miss". So operating points are defined by target sensitivity.

| Target sensitivity | Lesions reviewed per patient | Workload cut | Enrichment |
|---|---|---|---|
| 99% | 165.4 | 57% | 2× |
| 95% | 93.4 | 76% | 4× |
| 90% | 53.5 | 86% | 6× |
| 80% | 24.3 | 94% | 13× |
| 70% | 13.4 | 97% | 20× |
| 50% | 3.5 | 99% | 55× |

The most defensible claim is the first row: **at 99% sensitivity, review workload falls by 57%** (from about 385 to 165 lesions per patient). This is a prioritisation tool, not a rule-out tool.

**A banned phrasing.** An early run reported "52-fold enrichment in the riskiest 1%". That cut is arbitrary, and it lands exactly on the 50% sensitivity point. Quoting it invites the reading that the model misses half the cancers, so it is not used anywhere.

**The thresholds transfer to unseen patients.** The table above picks each threshold on all the data and measures it on the same data. A cross-fitted check picks the threshold on four folds and measures it on the fifth. At every target, the interval contains the target, and the optimism is at most 1.0 point. At the 99% target, the measured sensitivity is 0.9873 [0.9740, 1.0000].

**Low targets are less stable.** The fold-to-fold spread of measured sensitivity grows as the target falls: 0.024 at 99%, 0.072 at 95%, 0.124 at 90%, 0.182 at 80% and 0.197 at 50%. The headline point is also the most stable one. Lower targets should not be promised as a single number.

**The thresholds are not on a knife-edge.** Shifting a threshold by 25% costs 0.5 points of sensitivity at the 99% target, 1.3 at 95% and 2.3 at 90%.

---

## Subgroups

Subgroup results are read differently depending on whether the model received the variable.

| Axis | Given to the model? | What a gap means |
|---|---|---|
| sex, age, body site | yes | how the model uses that information |
| data centre, capture mode | no | indirect leakage: the model behaves differently without seeing the variable |

Groups with fewer than 10 positives are not reported. One centre, with 6 positives, was dropped by that rule.

**Ranking (ROC-AUC), gaps with non-overlapping intervals:**

- **Capture mode**, in all three arms (see above).
- **Body site.** Head and neck is the weakest site, 0.9066 [0.8717, 0.9384], against the lower extremity's 0.9591 [0.9384, 0.9773]. It is also the highest-prevalence site (0.65%, 6.6 times the average), and its risk is understated after calibration. It is disadvantaged twice.
- **Age, in arm B:** under 40, 0.9160, against 75 and over, 0.9826.

**No gap could be shown** for sex, for data centre, or for age in arm A. That means "not shown with this power", not "absent": 393 positives split into five age bands leave about 79 per band.

**One shared threshold does not give every subgroup the same sensitivity.** At the 99% target there is no problem: every subgroup stays at 0.982 or above. At the 90% target, gaps open.

- **Capture mode:** XP 0.8477 against white 0.9541, with non-overlapping intervals.
- **Sex, a hypothesis:** women 0.8440 [0.7664, 0.9063] against men 0.9197 [0.8843, 0.9549]. The intervals overlap, so no finding is claimed. The point gap of 0.076, however, is nine times the AUC gap between the sexes. The method point stands regardless: **ranking fairness is not threshold fairness.** Equal AUCs with different score distributions put one shared threshold at different points of each group's ROC curve.
- **Head and neck compensates expensively.** It keeps sensitivity at 0.9359, but reviews 39.1% of its lesions, against 9.6% to 15.8% at other sites.

---

## Independent assessment: PROBAST+AI

The project was also assessed with PROBAST+AI, a published tool for the risk of bias in prediction-model studies. The reason was to judge the work by the field's criteria rather than my own.

| Domain | Risk of bias | Source |
|---|---|---|
| 1. Participants and data | high | the dataset |
| 2. Predictors | high | the dataset |
| 3. Outcome | high | the dataset |
| **4. Analysis** | **low (7 of 7 signalling questions)** | **this work** |

The overall verdict is "high risk of bias", and it is reported as such. Its sources are separated, though: three domains come from the dataset, and the domain this work controls is clean.

**The heaviest item is partial verification.** Only 0.27% of ISIC 2024 lesions have a histopathology path; the other 99.73% count as benign because they were never biopsied. A sensitivity analysis was run on the histology-confirmed subset alone.

| Arm | Full data | Histology subset | Change |
|---|---|---|---|
| A | 0.9536 | 0.7283 [0.6920, 0.7630] | −0.2253 |
| B | 0.9548 | 0.7325 | −0.2223 |
| device-free tabular | 0.8522 | 0.6540 | −0.1982 |

Neither column is the true value. The full data flatters the model, because unbiopsied lesions are easy negatives. The subset penalises it, because only suspicious lesions remain. The truth lies between them. The comparative findings hold in both columns: the device's contribution, the image's contribution and the order of the arms do not change.

**Sample size.** Riley et al.'s criteria were applied to Stage 1.

| Features | Lesions needed | Events needed | Verdict |
|---|---|---|---|
| 11 (clinical only) | 19,817 | 19 | adequate |
| 1,035 (clinical + embedding) | 1,864,562 | 1,827 | inadequate |

The 1,035 figure is an upper bound, because tree ensembles do not estimate one coefficient per feature. Using a 1,024-dimensional representation with 393 positives is still statistically uncomfortable, and that is recorded rather than hidden.

---

## Where the results sit against published work

Comparing published numbers is only meaningful when the test set is shared. That is true for exactly one number in this project.

<p align="center">
  <img src="../assets/literature-roc.png" width="880" alt="Both stages' ROC curves with published systems shown as single operating points">
</p>

### Stage 1: the one directly comparable number

Arm A was scored on the same hidden test set as the competition entries, so it can be placed against them. The competition paper also reports an ablation of the winning model.

| | pAUC@80 | ROC-AUC |
|---|---|---|
| ISIC 2024 winner, all features | 0.1726 | 0.9668 |
| winner, patient context removed | 0.165 | 0.956 |
| winner, device metadata removed | 0.161 | 0.948 |
| **arm A (device-free)** | **0.15142** | |
| winner, image only | 0.142 | 0.922 |
| Marchetti et al. baseline | 0.032 | 0.704 |

Arm A sits above the winner's image-only variant and below its device-free variant. On the scale from random (0.02) to perfect (0.20), arm A covers 73.0% of the distance and the winner 84.8%. The competition was not won, and the conditions differ: the winner used an ensemble of three fine-tuned image networks plus gradient-boosted trees for the metadata; arm A is one frozen backbone, four clinical fields and one submission.

**A conflicting finding is recorded, not resolved.** The paper's ablation credits device metadata with about 0.012 pAUC; my measurement is −0.0003. Three hypotheses were written down.

1. Their metadata block may include the shortcuts I excluded.
2. My image channel may already carry what their metadata adds.
3. The two ablation designs differ.

None of the three was tested.

### Stage 2: why an AUC league table misleads

<p align="center">
  <img src="../assets/stage2-cohort-spread.png" width="860" alt="Stage 2's ROC-AUC on three cohorts next to pooled estimates from systematic reviews">
</p>

The most honest number to report for Stage 2 is a spread, not a rank. The same model scores 0.9512 on DERM12345 and 0.8646 on Derm7pt, and only the test set changes between them. That spread of 0.087 is larger than the gap to a commercial system (Moleanalyzer Pro, 0.918 on its own 100-lesion test, 0.033 below) and larger than the skin-tone gap reported in a review (0.07). Most of the variation in an AUC league table is cohort difficulty and case mix, not the algorithm.

What can still be said is narrower and defensible. The Derm7pt result sits inside the pooled band of systematic reviews, and the DERM12345 result sits above it. DERM12345 is a genuine external cohort: another country, another clinical workflow, histopathology-confirmed malignancy and zero overlap with training. Reviews note that external validation is the exception; one found that only 25 of 82 studies had done it.

---

## A note on figures

The figures recompute their own bootstrap intervals from the stored predictions. Their last digits can therefore differ slightly from the tables, which quote the original runs. For example, one figure shows DERM12345 as [0.924, 0.970], where the tables give [0.9238, 0.9720].
