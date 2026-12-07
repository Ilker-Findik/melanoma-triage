# What did not work

The final architecture was not designed up front. It is what remained after several reasonable ideas were measured and closed. This document records those ideas, because each closed one is part of the evidence for the design that survived.

One rule held throughout. A negative result is reported as measured, and a dead hypothesis is not replaced by a new one to rescue it. "Measured, and it is not there" is a result.

## Contents

1. [The original plan: three interpretable layers](#1-the-original-plan-three-interpretable-layers)
2. [A dataset that could not answer the question](#2-a-dataset-that-could-not-answer-the-question)
3. [Fine-tuning the backbone in Stage 1](#3-fine-tuning-the-backbone-in-stage-1)
4. [INT8 quantisation](#4-int8-quantisation)
5. [An earlier number, corrected](#5-an-earlier-number-corrected)
6. [Mistakes I caught in my own work](#6-mistakes-i-caught-in-my-own-work)

---

## 1. The original plan: three interpretable layers

The first design was built on PAD-UFES-20 phone photographs and aimed for interpretability. Three layers were to be combined by late fusion with an image model.

| Layer | Content |
|---|---|
| Layer 1 | patient questionnaire and examination: age, sex, body site, skin type, risk factors, lesion history |
| Layer 2 | YOLO segmentation, then hand-crafted ABCD morphometry: colour spread, asymmetry, border, compactness |
| Layer 3 | "ugly duckling": how far a lesion deviates from the same patient's other lesions |
| G | the image embedding |

On the main cohort (2,063 lesions, 1,280 patients, 983 malignant), the full fusion reached pAUC 0.1317 [0.1223, 0.1410] and ROC-AUC 0.902.

| Model | pAUC@80 |
|---|---|
| Layer 2 alone | 0.0674 |
| Layer 1 alone | 0.0864 |
| Layer 1 + Layer 2 | 0.1029 |
| G alone | 0.1187 |
| G + Layer 2 | 0.1193 |
| G + Layer 1 | 0.1280 |
| **G + Layer 1 + Layer 2** | **0.1317** |

The marginal contributions tell the story: the image adds +0.0289, the questionnaire +0.0124, morphometry +0.0037.

### Layer 3, the ugly duckling: a clean negative

The hypothesis was clinical folklore made measurable: a melanoma looks different from the same patient's other moles. It was tested on ISIC 2024, where patients have hundreds of lesions, in two feature sets.

| Feature set | Raw features | Raw + deviation | Change |
|---|---|---|---|
| device measurements | 0.1053 | 0.1025 | −0.0028 |
| my morphometry | 0.0759 | 0.0755 | −0.0004 |

This was not a power problem: 242 positive index lesions, with narrow error bars. The deviation features carried no information beyond the raw features. Alone, they retained 99.9% of the raw score in the device set and 85.6% in mine.

A rescue hypothesis was proposed: noisy shape features might be drowning the colour signal. It was tested with a block-wise diagnosis and refuted. No further rescue was attempted, and Layer 3 was removed.

### Layer 2, morphometry: real, small, and not worth its cost

Morphometry did not fail. Alone it reached pAUC 0.0674 and ROC-AUC 0.739, and it was fully interpretable. The strongest single feature was the colour spread on the a\* channel: 4.72 for malignant lesions against 3.28 for benign ones, p = 1.2e-90.

The problem was cost against benefit. Its marginal contribution, +0.0037 [+0.0008, +0.0070], was real in a paired test but only 2.8% of the full fusion. The embedding contributed seven times as much. Meanwhile the layer needed a trained YOLO model, mask audits, segmentation quality control on 2,298 images, and a fix for the domain shift from dermoscopy to phone photographs (Dice 0.414).

A comparison against the 3D device showed what hand-crafted features can and cannot reproduce. My colour features correlated well with the device's (ρ ≈ 0.54 and 0.53). Global shape correlated moderately (−0.28 for asymmetry, −0.32 for border). Compactness did not transfer at all, and diameter could not be produced.

**The lasting legacy was a limit, not a number.** Diameter cannot be recovered from an uncalibrated photograph: even a perfect mask correlates with it at only ρ = 0.19 (p = 0.31). That finding became the design principle behind the final four clinical fields ([D5](decisions.md#d5-four-clinical-fields-chosen-by-what-the-image-cannot-contain)).

### A handicap found in my own ablation

A second, independent pipeline was built to check the late fusion: early fusion, with everything in one gradient-boosted model.

| Early fusion | pAUC@80 |
|---|---|
| morphometry alone | 0.0679 |
| embedding alone | 0.1339 |
| embedding + morphometry | 0.1356 |

Two conclusions followed.

1. **A validation.** Morphometry alone scored 0.0679 here and 0.0674 in the late fusion. Two independent architectures gave the same number.
2. **A handicap in my own ablation.** The late fusion's image arm read a linear probe's predictions (0.1187). Gradient-boosted trees on the same embedding reach 0.1339. So the image arm in the ablation table was a lower bound, and a well-trained image-only model (0.1339) scores above the full fusion (0.1317) as a point estimate, with overlapping intervals. **"Fusion beats a well-trained image-only model" cannot be claimed**, and it is not.

---

## 2. A dataset that could not answer the question

PAD-UFES-20 gave a strong aggregate result and a weak answer to the question that matters most. The fused model's ROC-AUC was 0.902 overall and 0.6463 [0.5549, 0.7285] on melanoma alone, close to chance.

The cause is structural. The evaluated cohort held 51 melanomas, and 77% of its malignant lesions were basal cell carcinoma. A model can score well overall by recognising carcinoma. No architecture choice could fix that, so the project moved to ISIC 2024.

The general lesson: an aggregate metric can hide a failure on the subgroup that matters most. Break results down by diagnosis before claiming anything about the disease the system is named after.

---

## 3. Fine-tuning the backbone in Stage 1

Fine-tuning is the default way to adapt a foundation model, and in Stage 1 it lost twice. The full comparison is recorded in [D3](decisions.md#d3-stage-1-uses-a-frozen-backbone-and-gradient-boosted-trees).

<p align="center">
  <img src="../assets/frozen-vs-finetune.png" width="820" alt="Frozen backbone against two fine-tuning designs, with what was and was not measured">
</p>

**The first design (C)** followed PanDerm's own fine-tuning recipe, with deliberate changes: 8 epochs instead of 50, 50 negatives sampled per positive during training, mixing augmentations off, and a single output. Its 1-dimensional output was stacked with the clinical columns. It lost to the frozen arm by −0.0399 [−0.0559, −0.0252].

**The second design (C_fair)** removed the obvious objection, the 1-dimensional bottleneck, by stacking the full 1,024-dimensional fine-tuned embedding. It did worse: pAUC 0.0767, below a model that used no image at all (0.1078). Useless features would have left it near that baseline, so these features actively misled the model.

**The cause was diagnosed, not guessed.** Each fold had fine-tuned its own copy of the backbone. Cosine similarity between the folds' mean embeddings was 0.9990–0.9999 for the frozen arm and 0.2808–0.3709 for C_fair. Five fold models had learned five unrelated embedding spaces, and one tree ensemble was asked to read all five as if they were one.

**The lesson generalises: predictions stack, representations do not.** A probability means "risk" in every fold model. An embedding dimension means something different in each one. In hindsight, the 1-dimensional output of the first design was not only a bottleneck; it was also a protection.

**What remains unknown is recorded.**
- Measured: every design that included fine-tuning scored below the frozen backbone, in two designs and on three metrics, with narrow intervals.
- Not measured: how much of the gap comes from fine-tuning itself and how much from the stacking design.
- Interpretation, not tested: the most plausible cause is the data regime, 393 positives for a 355M-parameter model.

The arm was closed by the project owner's decision. The cleanest remaining test, frozen embedding alone against fine-tuned image alone, was not run.

---

## 4. INT8 quantisation

INT8 is the one optimisation in this project that was measured as faster, showed no significant metric loss, and was still rejected. On 1,500 dermoscopic images, ROC-AUC moved by −0.0006 [−0.0016, +0.0004] while latency fell from 200 to 119 ms. But the risk tier shown to the user changed for 3.7% of images.

An aggregate metric measures a ranking over a population. A user sees one tier for one lesion. A change the metric cannot see is still a change the user can. The full record is [D13](decisions.md#d13-no-int8-quantisation).

---

## 5. An earlier number, corrected

An earlier project on the same dermoscopy pool reported ROC-AUC 0.9491. Before building Stage 2 on that pool, two of its problems were measured.

1. **The label.** Only melanoma was positive, so the pool's 3,323 basal cell and 628 squamous cell carcinomas were labelled negative. For a single-stage system presented as skin-cancer detection, that teaches the model to call two common skin cancers benign.
2. **Duplicates.** The pool ships its own list of duplicate images: 1,132 groups, 37 of which span two different patient IDs. Even a patient-grouped split cannot catch those. The earlier project used neither the list nor a patient-grouped split.

Stage 2 keeps the melanoma-only label. That is correct for a second stage, because Stage 1 has already flagged carcinomas and Stage 2 does not claim to rule them out ([D6](decisions.md#d6-two-stages-with-different-positive-classes)). It fixes the duplicates, with a hard gate that no image belongs to two patients, and uses patient-grouped folds. The same pool then gave **0.9319, a drop of 0.017.** The drop had been predicted before the run. I report the lower number, because it is the correct one.

---

## 6. Mistakes I caught in my own work

Each of the mistakes below produced a plausible number before it was caught. They are listed because the habit of catching them is as much a part of the work as the model.

1. **The wrong statistical test.** Overlapping marginal intervals were read as "no difference". Corrected to a paired interval, a contribution I had dismissed turned out to be real. Every comparison since then is paired.
2. **A layer that was never fully computed.** A morphometry layer scored like a coin flip, because 1,882 of its 2,298 rows were fill. It was caught by looking at the predictions before reporting the result.
3. **An expectation about calibration.** I expected cross-fitted Platt scaling to preserve the ranking. A hard gate said it did not, and the gate was right. The fix was to separate the evaluation calibrator from the deployment calibrator.
4. **A wrong backbone call.** The robustness script extracted embeddings differently from the training notebook. An equality gate caught it before any robustness number was reported.
5. **A mislabelled table.** The first subgroup script described every audited axis as "excluded from the model". Sex, age and body site had in fact been given to it. The numbers were unaffected; the interpretation would not have been.
6. **An evaluation that did not match deployment.** The first draft of Stage 2 dropped carcinomas from evaluation as "easy negatives". It was corrected, because Stage 1 will send carcinomas to Stage 2 in deployment. The easy-negative worry was then measured instead of assumed.
7. **A misleading headline.** "52-fold enrichment in the riskiest 1%" sounded strong, but the cut was arbitrary and equalled the 50% sensitivity point. The phrasing is banned from every document.
8. **A one-sided stress test.** Both lighting degradations in the robustness test darkened the image; brightening had never been tested. The gap was noticed while writing the report and closed with a new measurement. A 1.6× brightening turned out to cost more than a 0.5× darkening.
9. **A claim without a trail.** A claim was removed from the technical report because the script that had produced it could not be found in the repository or its history. A number that cannot be reproduced is not reported.
