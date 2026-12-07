# Model card

This card describes the two models behind the system, following the structure of model cards for model reporting. It covers what each model is, what it is for, how it was evaluated, how it performs, where it fails, and what was not measured.

> [!WARNING]
> This is a research prototype, not a medical device. It is not a diagnosis, it is not a rule-out tool, and it must not be used for medical decisions.

## Contents

1. [Overview](#1-overview)
2. [Intended use](#2-intended-use)
3. [Data](#3-data)
4. [Evaluation design](#4-evaluation-design)
5. [Performance: Stage 1](#5-performance-stage-1)
6. [Performance: Stage 2](#6-performance-stage-2)
7. [Subgroups](#7-subgroups)
8. [Calibration](#8-calibration)
9. [Robustness](#9-robustness)
10. [Limitations](#10-limitations)
11. [Not measured](#11-not-measured)
12. [Conditions of use](#12-conditions-of-use)

---

## 1. Overview

The system has two models that answer two different questions, so their numbers must not be compared directly.

| | Stage 1: screening | Stage 2: melanoma grading |
|---|---|---|
| Question | is this lesion worth a specialist's time? | how suspicious is it for melanoma? |
| Positive class | any malignancy: melanoma, basal cell and squamous cell carcinoma | melanoma only |
| Input | phone-quality photograph, plus age, sex, body site and diameter | dermoscopic image only |
| Backbone | PanDerm ViT-L, frozen, 1024-d embedding | PanDerm ViT-L, partially fine-tuned (layer decay 0.65) |
| Classifier | LightGBM on embedding + 11 clinical columns, 5 fold models | the network's own head, 5 fold models |
| Calibration | Platt scaling, one global map | Platt scaling, fitted at the training pool's prevalence |
| Output | three-tier referral decision | 1-to-10 score and risk band |
| Served as | PyTorch backbone and LightGBM | ONNX Runtime, one fold online |

Both stages sit behind an out-of-domain gate that refuses non-skin images ([serving.md](docs/serving.md)).

---

## 2. Intended use

The intended use is **prioritisation**: ordering many lesions so that a specialist looks at the riskiest ones first. Total-body imaging produces about 385 lesions per patient, and the model says which to examine first.

**Intended users.** In a clinical setting, dermatology staff, under specialist supervision. The public demo exists to show the system and its reasoning, not to advise anyone.

**Out of scope.**
- **Diagnosis.** The output is a priority, not a diagnosis.
- **Ruling out.** No operating point reaches 100% sensitivity. "Not flagged as a priority" does not mean "harmless".
- **Use without a specialist.** The output is not meant to be acted on by a patient alone.
- **Absolute risk from a phone photograph.** "This lesion has an X% risk" cannot be stated for a phone photograph (section 8).
- **Other populations and devices without re-validation.** Performance outside the data described below is unknown.

---

## 3. Data

The two models were trained on separate data, and neither saw the other's test sets.

**Stage 1.** ISIC 2024 (SLICE-3D): 401,059 lesion crops from 3D total-body photography, 1,042 patients, 393 malignant (0.098%). The crops are 15 mm wide and close to phone quality by design.

**Stage 2.** A public merge of dermoscopy archives (ISIC 2019, ISIC 2020 and SLATMD): about 60,000 images, 5,479 melanomas (9.1%). The pool's own duplicate list was applied, with a hard gate that no image belongs to more than one patient.

**Excluded inputs.**
- **Shortcuts:** the contributing centre (malignancy rates differ 7.8× between centres) and the capture mode (2.5× between modes).
- **Label columns:** diagnosis fields and melanoma pathology fields, which describe the answer itself.
- **Device measurements:** excluded by design, since the point of the system is to work without the device. Measured, they add less than 0.005 pAUC once the image is present.
- **Stage 2 clinical fields:** measured to add nothing (−0.0011 ROC-AUC [−0.0031, +0.0011]).

---

## 4. Evaluation design

Every number in this card comes from predictions on data the scoring model did not see.

- **Splits:** stratified group K-fold, 5 folds, grouped by patient.
- **Predictions:** out-of-fold; each lesion is scored by the fold model that never saw it.
- **Intervals:** 95%, from a patient-grouped bootstrap with 2,000 resamples. Differences between models carry the interval of the difference.
- **Headline metric:** pAUC above 80% sensitivity (random ≈ 0.02, perfect = 0.20), with ROC-AUC alongside.
- **External tests:** the ISIC 2024 hidden test set for Stage 1 (one submission); DERM12345 and Derm7pt for Stage 2.

Full detail is in [evaluation.md](docs/evaluation.md).

---

## 5. Performance: Stage 1

**Discrimination.** Cross-validated on all 401,059 lesions at the true prevalence:

| Measure | Value |
|---|---|
| ROC-AUC | 0.9536 [0.9423, 0.9637] |
| pAUC@80 | 0.1630 |
| pAUC@88 | 0.0898 |
| ISIC 2024 hidden test, public split | 0.16359 |
| ISIC 2024 hidden test, private split | 0.15142 |

**Operating points on device images.** Thresholds chosen on the full data. A cross-fitted check showed at most 1.0 point of optimism.

| Target | Sensitivity [95% CI] | Specificity | Share flagged | Cancers missed (of 393) |
|---|---|---|---|---|
| 99% | 0.9924 [0.9832, 1.0000] | 0.5707 | 43.0% | 3 |
| 95% | 0.9517 [0.9268, 0.9734] | 0.7581 | 24.3% | 19 |
| 90% | 0.9008 [0.8680, 0.9312] | 0.8619 | 13.9% | 39 |
| 80% | 0.8015 [0.7589, 0.8454] | 0.9376 | 6.3% | 78 |
| 50% | 0.5013 [0.4508, 0.5534] | 0.9914 | 0.9% | 196 |

The headline: **at 99% sensitivity, review workload falls by 57%**, from about 385 to 165 lesions per patient.

**On phone photographs.** The service receives phone photographs, not device crops. On 2,290 phone photographs from PAD-UFES-20, the ranking held (ROC-AUC 0.8455 [0.8284, 0.8605]) and the probability scale did not: benign lesions scored 52 times higher than on device images. The live decision therefore uses thresholds measured on phone photographs.

| Diagnosis | Not flagged as a priority | Check recommended | Check is a priority |
|---|---|---|---|
| ordinary mole | 69.1% | 25.1% | 5.8% |
| seborrhoeic keratosis | 53.2% | 28.9% | 17.9% |
| basal cell carcinoma | 4.2% | 24.8% | 71.0% |
| melanoma | 9.6% | 36.5% | 53.8% |

Of 52 melanomas, 5 stay in the bottom tier, so 90.4% [82.6, 98.1] reach a referral tier. Of 1,085 cancers, 55 stay in the bottom tier. The thresholds were chosen and reported on the same dataset, which is 47.4% malignant.

---

## 6. Performance: Stage 2

**Discrimination.**

| Set | n | ROC-AUC |
|---|---|---|
| cross-validation | 60,000 | 0.9308 [0.9238, 0.9362] |
| **DERM12345 (external)** | 12,345 | **0.9512 [0.9238, 0.9720]** |
| Derm7pt, dermoscopic (external) | 872 | 0.8646 |
| Derm7pt, clinical photograph | 837 | 0.7296 |

DERM12345 comes from four Turkish institutions (2008–2021), with every malignant case biopsy-confirmed and zero overlap with training. The cross-validated score lies inside its interval, so the external score is not "higher"; the defensible reading is that there is no drop.

**Operating points on DERM12345.** These were chosen and measured on the same cohort, so they may be somewhat optimistic.

| Target | Sensitivity [95% CI] | Specificity | Precision | Share flagged | Melanomas missed (of 400) |
|---|---|---|---|---|---|
| 99% | 0.9900 [0.9734, 1.0000] | 0.4666 | 0.0585 | 54.8% | 4 |
| 95% | 0.9500 [0.8993, 0.9843] | 0.6898 | 0.0930 | 33.1% | 20 |
| 90% | 0.9025 [0.8367, 0.9543] | 0.8806 | 0.2020 | 14.5% | 39 |
| 80% | 0.8025 [0.7234, 0.8692] | 0.9504 | 0.3516 | 7.4% | 79 |
| 50% | 0.5000 [0.4067, 0.5925] | 0.9907 | 0.6431 | 2.5% | 200 |

**The model depends on its input type.** On the 834 Derm7pt lesions with both images, the dermoscopic image scores +0.1354 ROC-AUC [+0.0982, +0.1716] above the clinical photograph. A phone photograph sent to Stage 2 is outside its domain, and its result is invalid.

**What runs online.** The figures above are for the five-fold ensemble. Memory allows one fold model in the live service, and single-fold performance was not measured.

---

## 7. Subgroups

Stage 1 was audited by subgroup. Stage 2 was not.

**Ranking, gaps with non-overlapping intervals (Stage 1):**

| Axis | Weaker group | Stronger group |
|---|---|---|
| body site | head and neck, 0.9066 [0.8717, 0.9384] | lower extremity, 0.9591 [0.9384, 0.9773] |
| capture mode (never a model input) | XP, 0.9390 [0.9180, 0.9548] | white, 0.9674 [0.9552, 0.9772] |
| age (arm B only) | under 40, 0.9160 | 75 and over, 0.9826 |

**No gap could be shown** for sex, for data centre, or for age in the deployed arm. That means "not shown with this power", not "absent". Groups with fewer than 10 positives are not reported.

**Sensitivity at one shared threshold:**
- At the 99% target, every subgroup stays at 0.982 or above.
- At the 90% target, XP images reach 0.8477 [0.7947, 0.8992] against 0.9541 [0.9214, 0.9836] for white images.
- At the 90% target, women reach 0.8440 [0.7664, 0.9063] and men 0.9197 [0.8843, 0.9549]. The intervals overlap, so this is a hypothesis, not a finding.
- Head and neck keeps sensitivity at 0.9359, but reviews 39.1% of its lesions, against 9.6% to 15.8% at other sites.

**Known weakness: head and neck.** It is the highest-prevalence site (0.65%, 6.6 times the average), the weakest-ranked, and the one whose risk the calibrator understates most (1.61-fold).

---

## 8. Calibration

Calibration was checked separately from ranking, and the two stages have different limits.

**Stage 1 on device images.** Raw scores under-predicted prevalence 11.4-fold, with a calibration slope of 0.7788 [0.7447, 0.8103]. After Platt scaling the slope is 0.9816 [0.9565, 1.0114]. Two subgroups remain under-predicted: head and neck (1.61-fold) and "3D: white" images (1.28-fold). Brier score and ECE are not used as evidence, because a constant model scores almost as well on both at this prevalence.

**Stage 1 on phone photographs.** The calibrated probability is on the device scale, and on phone photographs benign lesions score 52 times higher. The three-tier decision corrects this with re-measured thresholds, but that is a threshold transfer, not a calibration. The probability shown under technical details should not be read as a risk for a phone photograph.

**Stage 2.** The calibrator assumes the training pool's 9.1% melanoma prevalence. On DERM12345 (3.24% prevalence) it overstated risk 2.3-fold. In any other population its probability is wrong; the risk band and the ranking are unaffected.

---

## 9. Robustness

Stage 1 was tested on synthetic degradations of 30,393 lesions, including all 393 positives. Only the image was degraded, so every loss belongs to the image channel.

| Degradation | ROC-AUC | Change [95% CI] | pAUC loss |
|---|---|---|---|
| none | 0.9524 | | |
| rotation 15° | 0.9501 | −0.0023 [−0.0082, +0.0029] | 1.1% |
| blur, moderate | 0.9465 | −0.0058 [−0.0118, −0.0003] | 3.3% |
| rotation 45° | 0.9435 | −0.0088 [−0.0151, −0.0031] | 4.0% |
| JPEG, moderate | 0.9349 | −0.0177 [−0.0257, −0.0097] | 8.3% |
| darkening, moderate | 0.9302 | −0.0222 [−0.0316, −0.0133] | 11.3% |
| blur, heavy | 0.9281 | −0.0245 [−0.0354, −0.0142] | 12.1% |
| JPEG, heavy | 0.8920 | −0.0606 [−0.0774, −0.0453] | 26.9% |
| darkening, heavy | 0.8161 | −0.1366 [−0.1650, −0.1107] | 56.3% |

On a separate local set of 1,193 lesions, brightening was worse than darkening: 1.6× brightening cost −0.0559, against −0.0207 for 0.5× darkening.

These results are a lower bound on real-world damage. The degradations were synthetic, applied one at a time, and applied to calibrated device crops. Stage 2 was not stress-tested.

---

## 10. Limitations

These limits were measured.

1. **Head and neck** is ranked worst and calibrated worst, in the highest-prevalence site (section 7).
2. **Capture mode leaks through the image.** It was never a model input, yet it shows up in ranking, calibration, thresholds and all three Stage 1 arms.
3. **Light and compression** are the dominant image failures (section 9).
4. **Partial verification.** Only 0.27% of ISIC 2024 labels are confirmed by histopathology. On that subset, Stage 1 scores 0.7283 [0.6920, 0.7630]. The truth lies between the full-data and subset numbers; the comparative findings hold in both.
5. **Sample size.** By Riley et al.'s criteria, a model with 1,035 features would need 1,827 events; Stage 1 has 393. The figure is an upper bound for tree ensembles, but the tension is real.
6. **A diameter artefact in the training data.** Recorded diameters below 2.5 mm carry 26% of the malignancies in 1.1% of the lesions. The service guards against it (empty → training median; below 2.5 mm → 2.5 mm, with a warning), but genuinely tiny lesions are affected too.
7. **Phone thresholds** were chosen and reported on one public dataset with 52 melanomas.

---

## 11. Not measured

This card does not claim any of the following.

- **End-to-end sensitivity** of the two stages together.
- **Single-fold performance** of the live Stage 2.
- **Stage 2 subgroups, calibration by subgroup, and robustness.**
- **Performance by skin type.** Skin type is not an input and was not audited.
- **A melanoma-only breakdown of Stage 1** on ISIC 2024.
- **Intersectional subgroups**, for example young patients with head and neck lesions; 393 positives would leave the cells empty.
- **The benefit of group-specific thresholds or calibrators**; only their need was shown.
- **Sensitivity to framing**, that is, a crop wider or narrower than the training scale.
- **Prospective performance** in any clinic.

---

## 12. Conditions of use

These conditions are part of the system, not suggestions. The decision was to state them as requirements rather than enforce them in code ([D15](docs/decisions.md#d15-no-image-quality-gate-in-code)).

1. **Light:** good, even lighting. Light is the largest single source of error, and a 1.6× brightening cost more than a 0.5× darkening.
2. **Compression:** an uncompressed or lightly compressed photograph. Heavy compression, typical of images forwarded through messaging apps, cost 26.9% of pAUC.
3. **Framing:** the lesion centred and photographed close up.
4. **Diameter:** a measured value, ideally from a scale reference in the frame. A typed guess below 2.5 mm is treated as 2.5 mm.
5. **The right image for each stage:** a phone photograph for Stage 1, a dermoscopic image for Stage 2.
6. **A specialist in the loop:** the output orders lesions for review; it never replaces one.
