# Melanoma Triage

**Skin lesion triage without specialised hardware: an industry cost question, turned into a measurement and shipped as a live service.**

[Live demo](https://melanom.ilkerfindik.com) · [Project page](https://melanom.ilkerfindik.com/project) · [Decision log](docs/decisions.md) · [Model card](MODEL_CARD.md)

<p align="center">
  <img src="assets/same-lesion-two-modalities.jpg" width="880" alt="Four lesions, each shown as an ordinary photograph and as a dermoscopic image, with the scores of both stages">
</p>
<p align="center"><sub>Four Derm7pt lesions, each shown as a clinical photograph (top) and a dermoscopic image (bottom). On the photograph, Stage 1 sends both melanomas to a referral tier and lets the other two pass. On dermoscopy, Stage 2 grades them 10 and 8 out of 10 against 6 and 2. The four were picked by the dataset's own low-difficulty label, without looking at model output.</sub></p>

> [!NOTE]
> **The code is private.** This repository is the engineering record of the project: the question, the constraints, the options I tried, the evidence behind each decision, and what is still not proven. I am happy to walk through the code in an interview.

## At a glance

| | |
|---|---|
| **Question** | How much of an expensive 3D imaging device's signal survives in an ordinary photograph? |
| **Answer** | Once the photograph is available, the device's 33 measurements add less than 0.005 pAUC. The paired 95% interval is [−0.0054, +0.0040] over 401,059 lesions. |
| **External check** | One submission per arm to the hidden ISIC 2024 test set. My cross-validation said 0.1630; the public test said 0.16359. |
| **Stage 1** (photo + 4 fields) | Cross-validated ROC-AUC 0.954 on 401,059 lesions. At 99% sensitivity, review workload drops by 57%. |
| **Stage 2** (dermoscopy) | ROC-AUC 0.951 [0.924, 0.972] on an independent cohort of 12,345 images from four Turkish institutions. |
| **Deployment** | Both stages run behind one HTTP service on a single ARM CPU core, with no GPU and a 5 GiB memory limit. |

## Contents

1. [The problem and its constraints](#1-the-problem-and-its-constraints)
2. [How the system works](#2-how-the-system-works)
3. [The main finding: the photograph subsumes the device](#3-the-main-finding-the-photograph-subsumes-the-device)
4. [Decisions and the evidence behind them](#4-decisions-and-the-evidence-behind-them)
5. [Keeping the numbers honest](#5-keeping-the-numbers-honest)
6. [What did not work](#6-what-did-not-work)
7. [Stress tests](#7-stress-tests)
8. [Explainability: two methods, chosen by the architecture](#8-explainability-two-methods-chosen-by-the-architecture)
9. [Running it on one CPU core](#9-running-it-on-one-cpu-core)
10. [What is not claimed](#10-what-is-not-claimed)
11. [Lessons](#11-lessons)
12. [What comes next](#12-what-comes-next)

Deeper records: [decision log](docs/decisions.md) · [evaluation and audits](docs/evaluation.md) · [what failed](docs/what-failed.md) · [serving](docs/serving.md) · [model card](MODEL_CARD.md)

---

## 1. The problem and its constraints

The project started as a cost question and became a measurement question.

3D total-body photography systems such as the Canfield VECTRA WB360 image a patient's whole skin and produce dozens of geometric and colour measurements for every lesion. Such a device is expensive. The question I was given was blunt: *the device is costly, so take every feature we can get without it. How good can we be?*

I restated it as a quantity that can be measured: **the device's added value once an ordinary photograph is already available.** Everything else in this repository follows from treating that as a measurement and not an opinion.

Five constraints shaped the design. Each one ruled out a common default.

| Constraint | Value | What it forced |
|---|---|---|
| Class balance | 393 malignant in 401,059 lesions (0.098%) | Accuracy is meaningless here. The headline metric is pAUC above 80% sensitivity. |
| Lesions per patient | about 385 | Every split, interval and bootstrap is grouped by patient. |
| Serving hardware | one ARM core, no GPU, 5 GiB | ONNX Runtime, lazy loading, and one inference slot instead of more workers. |
| Input in the field | an uncalibrated phone photograph | Absolute lesion size has to come from outside the image. |
| Claims | must survive someone else's test | One submission per arm, and intervals on differences, not on single models. |

**The metric.** pAUC@80 is the area under the ROC curve above 80% sensitivity. A random model scores about 0.02 and a perfect one 0.20. I chose it because a screening threshold that misses cancers is never used, so full ROC-AUC rewards behaviour in a region nobody operates in. It is also the ISIC 2024 leaderboard metric, so the result can be placed next to 2,739 competing teams.

**Non-goals.** The system is not a diagnostic device; it orders lesions for review. Its answer to a phone user is a referral tier, not "your risk is X%", for reasons measured in [section 7.3](#73-from-device-crops-to-phone-photographs). It has not been validated prospectively.

---

## 2. How the system works

The system has two stages because one camera cannot answer both clinical questions.

```mermaid
flowchart TB
    subgraph S1["Stage 1 · screening"]
        direction LR
        E["PanDerm ViT-L, frozen<br/>1024-d embedding"] --> L["LightGBM, 5 folds<br/>embedding + 11 clinical columns"]
        L --> C["Platt calibration<br/>one global monotone map"]
        C --> T["Three-tier referral decision<br/>thresholds measured on phone photos"]
    end
    subgraph S2["Stage 2 · melanoma grading"]
        direction LR
        F["PanDerm ViT-L, partially fine-tuned<br/>ONNX Runtime"] --> S["Score 1 to 10<br/>calibrated probability<br/>operating point"]
    end
    P["Phone photograph"] --> G1{"Out-of-domain gate<br/>CLIP, zero-shot"}
    Q["Age · sex · body site · diameter"] --> L
    G1 -->|not skin| X["Refused: HTTP 422"]
    G1 -->|skin| E
    T -->|"flagged: dermoscopy taken"| D["Dermoscopic image"]
    D --> G2{"Out-of-domain gate"}
    G2 -->|not skin| X
    G2 -->|skin| F
```

**Stage 1 screens.** A phone photograph passes through a frozen PanDerm ViT-L, a dermatology foundation model, and becomes a 1024-dimensional embedding. Four clinical fields (age, sex, body site, diameter) become 11 one-hot columns. LightGBM scores the combined vector, Platt scaling calibrates the score, and two thresholds turn it into a three-tier referral decision. The response never contains a raw probability.

**Stage 2 grades.** A dermoscopic image passes through a partially fine-tuned PanDerm ViT-L; lower blocks barely move because of layer-wise learning-rate decay. It takes no clinical fields. They were measured here and added nothing: −0.0011 ROC-AUC [−0.0031, +0.0011]. It was trained and cross-validated on about 60,000 dermoscopic images from public archives, 5,479 of them melanomas, after duplicate cleaning.

**The two stages answer different questions**, so their numbers must not be compared directly.

| | Stage 1 | Stage 2 |
|---|---|---|
| Input | phone-quality photograph + 4 fields | dermoscopic image |
| Positive class | any malignancy: melanoma, basal cell and squamous cell carcinoma | melanoma only |
| Question | is this lesion worth a specialist's time? | how suspicious is it for melanoma? |

Stage 2 counts carcinomas as negatives on purpose. In deployment, Stage 1 flags carcinomas too, so evaluating Stage 2 without them would not represent the traffic it actually receives. Stage 2 also never claims to rule carcinoma out.

That choice raises an obvious objection: easy negatives could inflate the score. It was measured. Restricting the negatives to naevi alone *raised* the score, from 0.9319 to 0.9340. For this model, carcinomas and the other non-naevus lesions are slightly harder negatives than moles, not easy ones.

**Why two stages and not one.** The Derm7pt dataset contains a clinical photograph and a dermoscopic image of the same lesions. Same patients, same prevalence; only the camera changes. Dermoscopy scored 0.8646 ROC-AUC and the photograph 0.7296. On the 834 lesions that have both images, the paired difference is **+0.1354 [+0.0982, +0.1716]**. The dermatoscope adds real information. The sensible place to spend it is on the slice Stage 1 has already flagged, not on everyone.

---

## 3. The main finding: the photograph subsumes the device

To isolate the device's contribution, I built arms that share the same backbone, the same folds and the same evaluation, and differ only in their inputs.

| Arm | Inputs | ROC-AUC | pAUC@80 |
|---|---|---|---|
| Baseline: device-free tabular | 11 clinical columns, no image | 0.8522 | 0.1078 |
| Baseline: device tabular | 11 + 33 device measurements, no image | 0.9389 | 0.1516 |
| **A: device-free** | 11 columns + 1024-d image embedding | **0.9536** | **0.1630** |
| B: with device | 44 columns + 1024-d image embedding | 0.9548 | 0.1628 |

All arms were scored on all 401,059 lesions at the true prevalence, with no subsampling. The differences below come from a paired, patient-grouped bootstrap: both models are rescored on the same resampled patients, and the interval belongs to the difference itself.

<p align="center">
  <img src="assets/device-vs-photograph.png" width="880" alt="Forest plot of paired differences in pAUC: device measurements, image and diameter">
</p>

The figure reads in four steps.

1. **The null is narrow.** On top of the image, the device adds −0.0003 [−0.0054, +0.0040]. This is an equivalence statement, not a failure to find a difference: if the device adds anything, it is less than 0.005. The other two metrics agree (pAUC@88 [−0.0058, +0.0026]; ROC-AUC [−0.0042, +0.0060]).
2. **The device's signal is real but redundant.** Without the image, the same 33 measurements add +0.0438. The information exists; the photograph already carries it.
3. **The relationship is asymmetric.** The image still adds +0.0111 on top of the device, and that interval excludes zero. The image subsumes the device; the reverse does not hold.
4. **One column is the exception.** Recorded diameter adds +0.0198 even when the image is present. The reason is physical. An uncalibrated photograph has no absolute scale: even a perfect segmentation mask correlates with the recorded diameter at only ρ = 0.19 (p = 0.31). This is an information limit, not a capacity limit, and it became the design principle: **clinical fields exist to supply what the image physically cannot contain, not to repeat what it already shows.**

**A claim I did not make.** Arm A beats the device-only tabular baseline on pAUC@80 (+0.0114) and on ROC-AUC (+0.0147). On pAUC@88 the interval includes zero (+0.0100 [−0.0002, +0.0223]). So the honest wording is "at least as good as the device, probably slightly better". "The phone beats the device" is not claimed anywhere.

### Verified by someone else

Cross-validation, however carefully built, still draws on one data pool. So both arms went to the hidden ISIC 2024 test set (370,704 lesions, 342 malignant), with **one submission each and no tuning after seeing the score.**

| Arm | My cross-validation | Kaggle public | Kaggle private |
|---|---|---|---|
| A: device-free | 0.1630 | 0.16359 | **0.15142** |
| B: with device | 0.1628 | 0.16712 | 0.15525 |
| B − A | −0.0003 | +0.00353 | +0.00383 |

Two conclusions follow.

- **The cross-validation is not optimistic.** Arm A scored 0.1630 internally and 0.16359 on the public test split, a gap of 0.0006. Leakage would have shown up as an internal score well above the external one. The private split came in lower (0.15142), but the two splits of the same test set differ from each other by 0.01217 for the same predictions, so that gap is within the test set's own noise.
- **The device's external contribution falls inside the reported interval.** Kaggle measured +0.00383, near the upper end of [−0.0054, +0.0040] but inside it. That is why the headline says "less than 0.005" and not "zero".

The Kaggle difference has no interval of its own, because lesion-level test data is not available. The same noise band applies to it: 0.01217 is three times the B − A gap.

**Where this sits.** On the pAUC@80 scale, random is 0.02 and perfect is 0.20. Arm A's private score covers 73.0% of that distance; the winning entry (0.17264) covers 84.8%. The winner used an ensemble of three fine-tuned image networks plus gradient-boosted trees. Arm A is one frozen backbone, four clinical fields and one submission. The competition was not won, and the comparison is not like for like. The full comparison is in [evaluation.md](docs/evaluation.md#where-the-results-sit-against-published-work).

---

## 4. Decisions and the evidence behind them

Every design decision below was settled by a measurement, and several go against a common default. The [decision log](docs/decisions.md) records each one in full: context, options, evidence, consequences, and how the decision is enforced in code.

| # | Decision | Default I did not take | Deciding evidence |
|---|---|---|---|
| 1 | Headline metric is pAUC@80 | accuracy, or ROC-AUC alone | A model that calls everything benign scores 99.902% accuracy. |
| 2 | Patient-grouped splits everywhere | random lesion splits | About 385 lesions per patient share one patient's skin, camera and session. |
| 3 | Frozen backbone + LightGBM in Stage 1 | fine-tune the ViT | Every fine-tuned setup scored lower: −0.0399 [−0.0559, −0.0252]. |
| 4 | Fine-tuning in Stage 2 | keep it frozen | 5,479 positives instead of 393. No frozen arm was run there, so "fine-tuning wins" is not claimed. |
| 5 | Four clinical fields only | a 14-field questionnaire, hand-crafted ABCD features | Morphometry added +0.0037 against the embedding's +0.0289; diameter adds +0.0198 even with the image. |
| 6 | Two stages | one model for both questions | Paired Derm7pt: dermoscopy adds +0.1354 [+0.0982, +0.1716]. |
| 7 | Platt scaling, not isotonic | the best calibration metric | Isotonic calibrated better but cut ROC-AUC to 0.9496. The product is a ranking. |
| 8 | Separate evaluation and deployment calibrators | one cross-fitted calibrator | Five cross-fitted maps are not jointly monotone; they moved operating points by 6.0 lesions per patient. |
| 9 | Three-tier decision for phone photos | a device-derived probability | Benign phone photos score 52× higher; the device threshold flags 100% of them. |
| 10 | Lower tier at the 95% sensitivity point | the 90% point, or Youden's J | Melanomas left in the bottom tier: 8 of 52 at 90%, 5 at 95%, 15 at Youden's J. |
| 11 | CLIP zero-shot gate | a YOLO lesion detector | YOLO saw a lesion in a code-editor screenshot (0.40). CLIP left a 93-point gap between lesions and unrelated images. |
| 12 | ONNX Runtime for Stage 2 | PyTorch | Cold start fell from 120–130 s to 29 s, with identical outputs. |
| 13 | No INT8 quantisation | INT8, 200 → 119 ms | AUC held, but the risk tier shown to users changed for 3.7% of images. |
| 14 | One inference slot and a queue | more workers | A second worker means a second ViT-L in 5 GiB. With eight concurrent requests, the home page went from 32.1 s to 0.36 s. |
| 15 | No image-quality gate in code | a low-light gate or a tabular fallback | Light is the dominant failure. In severe low light the fallback was also weak (0.8511 vs 0.8161, unpaired), so the defence became a stated condition of use. |

---

## 5. Keeping the numbers honest

In medical imaging a high score is easy to produce; showing that it comes from the model's skill is the hard part. Five practices did that work, and the [evaluation record](docs/evaluation.md) documents each one.

**First practice: patients, not lesions, are the unit.** Splits, bootstraps and subgroup intervals are all grouped by patient. With about 385 lesions per patient, anything else would let the model score patients it had already seen.

**Second practice: a difference gets its own interval.** Early on I read two overlapping marginal intervals as "no difference". That was the wrong test. When two models are scored on the same data, the comparison is paired and the difference needs its own interval. Corrected, a contribution I had dismissed turned out to be real (+0.0037 [+0.0008, +0.0070]). Every comparison since then is paired.

**Third practice: external checks I could not tune against.** Kaggle got one submission per arm, so nothing was adjusted after seeing a score. For DERM12345, a hard gate measured zero overlap with the training data.

**Fourth practice: hard gates in code.** Some measurements are protected by assertions that stop the pipeline instead of letting it continue quietly.

| Gate | What it verifies |
|---|---|
| Fold alignment | fold and label agreement across the out-of-fold files of different arms (1.000) |
| Kaggle package | regenerated predictions match the recorded ones (Spearman ρ = 1.00000) |
| Data integrity | two independent read paths give the same ROC-AUC (0.9536) |
| ONNX equality | ONNX and PyTorch outputs are identical (difference 0.0000) |
| Embedding equality | a re-computed clean embedding equals the stored one |

The last gate caught a real bug. The first version of the robustness script called the backbone differently from the training notebook. Without the gate, the comparison would have measured two different things and reported a confident, wrong answer.

**Fifth practice: audit my own pipeline.** I found four problems in my own work, and closed each one.

1. **A form leak.** Whether a questionnaire form was complete predicted malignancy better than the image did (probe pAUC 0.1448). It encoded how records were collected, not the lesion: 99.6% of malignant lesions had a complete form.
2. **Shortcuts.** Malignancy rates differ 7.8× between data centres and 2.5× between capture modes, so both were excluded. A third shortcut surfaced later: one device column is the device's own neural-network confidence score.
3. **An integrity fault.** A layer that looked useless (pAUC 0.0211) had only 416 unique values across 2,298 rows. It had never been fully computed. Once computed, it scored 0.0674.
4. **Label columns.** Diagnosis fields (`iddx_*`) and melanoma pathology fields describe the answer itself, so they were excluded from the start.

**Removing a shortcut from the feature list does not remove it.** Capture mode was never given to any model, yet it resurfaced four times: in ranking (0.9390 vs 0.9674, non-overlapping intervals), in calibration, in thresholds, and in all three arms. The model learns it from the image itself. The conclusion is to measure shortcuts, not just delete them.

An independent tool separates the same two sources of risk. Under PROBAST+AI, the **analysis domain is clean on seven of seven signalling questions**. The overall verdict is still "high risk of bias", and that comes from the dataset. The worst item is partial verification: only 0.27% of ISIC 2024 lesions have a histopathology path.

---

## 6. What did not work

The final architecture was not designed up front; it is what remained after several reasonable ideas were measured and closed. The full record is in [what-failed.md](docs/what-failed.md).

**An interpretable three-layer design.** The first plan stacked a patient questionnaire, hand-crafted ABCD morphometry and an "ugly duckling" layer: how far a lesion deviates from the same patient's other lesions. The ugly-duckling layer added nothing (−0.0028 and −0.0004), measured on 242 positive index lesions with narrow error bars. Morphometry added a real but small +0.0037 that did not pay for a segmentation pipeline. Its lasting contribution was a discovery: lesion diameter cannot be recovered from an uncalibrated photograph.

**A dataset that could not answer the question.** On PAD-UFES-20 the fused model reached ROC-AUC 0.902, but on melanoma alone it scored 0.646 [0.555, 0.729]: the evaluated cohort held 51 melanomas, and 77% of its malignancies were basal cell carcinoma. The aggregate hid the failure. No architecture could fix it, so the work moved to ISIC 2024.

**Fine-tuning the backbone in Stage 1.** Two designs were tried and both lost to the frozen backbone. The second scored *below* a model that used no image at all. Useless features would have left it near that baseline, so these actively misled the model. The cause was diagnosed: five fold models had learned five unrelated embedding spaces (cosine similarity 0.28 to 0.37 between fold means, against 0.999 for the frozen arm). The lesson was general: **predictions stack, representations do not.**

**INT8 quantisation.** It was faster and the AUC difference was not significant. It was rejected because the user-facing risk tier changed for 3.7% of images.

**An earlier number.** An earlier project on the same dermoscopy pool reported ROC-AUC 0.9491. It had not used the pool's own duplicate list (1,132 groups, 37 of them spanning two different patient IDs, which even patient-grouped splits cannot catch), and it had not grouped its splits by patient. With the duplicates cleaned and patient-grouped folds, the same pool gave 0.9319, a drop of 0.017. I report the lower, correct number.

<p align="center">
  <img src="assets/frozen-vs-finetune.png" width="820" alt="Frozen backbone versus fine-tuning: what was measured and what was not">
</p>

---

## 7. Stress tests

A model that works on clean benchmark crops can still fail where it is used. Four stress tests probed that gap.

### 7.1 Image degradation

Eight synthetic degradations were applied to 30,393 lesions (all 393 positives) and scored with a paired bootstrap. Only the image was degraded; the clinical fields stayed clean, so every loss belongs to the image channel.

<p align="center">
  <img src="assets/robustness.png" width="880" alt="Effect of rotation, blur, JPEG compression and lighting on Stage 1">
</p>

- **The damage order is light ≫ JPEG > blur ≈ rotation.** Severe darkening costs 56.3% of pAUC; a 15° rotation has no demonstrable effect.
- **Over-exposure hurts more than moderate darkening.** The first test only darkened images, a gap noticed while writing the report. A follow-up on a local set of 1,193 lesions (all 393 positives) closed it: 1.6× brightening costs −0.0559 ROC-AUC, while 0.5× darkening costs −0.0207. The mechanism is clipping: a saturated pixel cannot be recovered, a darkened one can.
- **This is a lower bound.** The degradations are synthetic, applied one at a time, and applied to calibrated 15 mm crops. A real phone produces them together, through different optics.

I did not add a quality gate to the service. Light and compression became stated conditions of use in the interface and the model card. In severe low light, even the tabular-only fallback performs poorly, so a fallback would not have rescued those cases.

### 7.2 Subgroups

Two kinds of axis are read differently. For sex, age and body site, which the model receives, a gap shows how it uses that information. For data centre and capture mode, which it never receives, a gap means indirect leakage.

- **Head and neck is disadvantaged twice.** It is the weakest site (ROC-AUC 0.9066 against 0.9591 on the lower limbs) and the highest-prevalence site (0.65%, 6.6× the average). Even after calibration, its risk is understated 1.61-fold.
- **Capture mode leaks through the image.** XP-mode images score 0.9390 and white-light images 0.9674, with non-overlapping intervals, although the model never saw that variable.
- **Ranking fairness is not threshold fairness.** At a 90% sensitivity target, women reach 0.844 and men 0.920. The intervals overlap, so this is a hypothesis, not a finding. The method point still stands: equal AUCs do not guarantee equal sensitivity at one shared threshold.

### 7.3 From device crops to phone photographs

The model was trained on calibrated crops from a 3D imaging device, but the service receives ordinary phone photographs. I sent all 2,298 photographs of an independent phone dataset (PAD-UFES-20) through the running service. The out-of-domain gate refused 8 of them, a false refusal rate of 0.35%.

- **The ranking survives.** ROC-AUC is 0.845 [0.828, 0.861], against 0.954 on device images.
- **The probability scale does not.** The median calibrated probability of a benign lesion rises from 0.017% on device images to 0.886% on phone photos, a 52-fold shift. The 95% sensitivity threshold chosen on device images flags 100% of the phone photographs, which is the same as saying nothing.

So Stage 1's answer is now a three-tier decision on thresholds re-measured on phone photographs. The 1-to-10 score and the five risk bands were removed; the calibrated probability survives only under technical details.

| Diagnosis (2,290 photos that passed the gate) | Not flagged as a priority | Check recommended | Check is a priority |
|---|---|---|---|
| Ordinary mole | 69.1% | 25.1% | 5.8% |
| Seborrhoeic keratosis | 53.2% | 28.9% | 17.9% |
| Basal cell carcinoma | 4.2% | 24.8% | 71.0% |
| Melanoma | 9.6% | 36.5% | 53.8% |

The lower threshold sits at the 95% sensitivity point. The reason is melanoma: the 90% point left 8 of 52 melanomas in the bottom tier, and the 95% point leaves 5, so 90.4% [82.6, 98.1] of melanomas reach a referral tier. The point that maximises Youden's J was measured too and rejected, because it left 15.

The bottom tier is labelled "not flagged as a priority", never "no need to see a doctor", because 55 of 1,085 cancers still land there. This is a threshold transfer, not a calibration: the phone dataset is 47.4% malignant and is not the deployment population.

### 7.4 A defect in the training data

Re-measuring the phone thresholds exposed a flaw in the training data itself. Recorded diameter and malignancy have a U-shaped relationship, and the left arm is an artefact. Lesions recorded below 2.5 mm are 1.1% of the data but carry 26% of the malignancies. Between 0 and 1.5 mm the malignancy rate is 53 times the base rate, while the 2.5 to 3.0 mm bin sits at 0.2 times.

Half a millimetre of recorded width cannot change cancer risk fifty-fold. The likely explanation is recording: when the device could not measure, or the record was wrong, a small diameter was written down.

The model had learned the artefact. On the same image, typing 2 mm instead of 3 mm raised the calibrated probability 23-fold, and leaving the field empty behaved exactly like typing 1 mm. Now an empty field takes the training median (3.37 mm), and values below 2.5 mm are raised to 2.5 mm with a warning. After the fix, the same 2 mm to 3 mm step moves the prediction 1.37-fold.

---

## 8. Explainability: two methods, chosen by the architecture

The two stages are explained with different methods, and the reason is architectural, not stylistic.

<p align="center">
  <img src="assets/gradcam-stage2.jpg" width="860" alt="Grad-CAM maps for Stage 2">
</p>

**Stage 2 uses Grad-CAM** because it is one end-to-end network, so gradients flow from the score back to the image. I adapted it for a vision transformer: a hook on the last block's normalisation layer, channel weights from token-averaged gradients, and maps averaged over the five folds.

The map is a 14 × 14 grid, one cell per 16-pixel patch, so it locates regions, not individual dots. The examples come from the external cohort, which no fold saw in training. Where the score is near zero there is almost nothing to attribute, and per-image scaling turns the remainder into visible noise. Those maps should be read as empty.

<p align="center">
  <img src="assets/occlusion-stage1.jpg" width="860" alt="Occlusion sensitivity maps for Stage 1">
</p>

**Stage 1 cannot use Grad-CAM.** Its backbone is frozen and its classifier is a gradient-boosted tree ensemble, so there is no end-to-end gradient. It uses occlusion sensitivity instead: blur one 42 × 42 region at a time, with a 14-pixel stride, and record how much the logit of the calibrated risk falls.

I blur instead of pasting a flat grey patch, because a sharp-edged grey square is an anomaly in its own right for a vision transformer, and it flipped the sign of the map. Blurring keeps local colour statistics and removes structure.

Neither map shows "where the model looks". Occlusion measures how the output responds when a region is removed. Grad-CAM measures how the output's gradient distributes over regions. Both are related to attention, and neither is the same thing.

---

## 9. Running it on one CPU core

The model did not stay in a notebook. It runs as a containerised FastAPI service on a single ARM core with no GPU and a 5 GiB memory limit, and the engineering there was driven by measurement too. The details are in [serving.md](docs/serving.md).

<p align="center">
  <img src="assets/interface.jpg" width="880" alt="Stage 1 interface: phone photo, clinical fields and a three-tier decision">
</p>

<table>
  <tr>
    <td width="50%"><img src="assets/stage2-response.jpg" alt="Stage 2 response with technical details"></td>
    <td width="50%"><img src="assets/out-of-domain-refusal.jpg" alt="A non-skin image is refused before either model runs"></td>
  </tr>
  <tr>
    <td><sub>Stage 2's response names its own limits: the population its calibrator was fitted on, and that the live service runs one of five folds.</sub></td>
    <td><sub>A non-skin image is refused on upload, before either model runs. A request sent anyway returns HTTP 422.</sub></td>
  </tr>
</table>

- **The out-of-domain gate came from an incident.** A meme collage uploaded to the live service received 8 out of 10, "medium-high risk". The model was not uncertain outside its domain; it was confidently wrong. A zero-shot CLIP gate now runs first. On 32 lesions and 14 unrelated images it left a 93-point gap, and on 2,298 real phone photographs of lesions it refused 8. A YOLO detector was rejected for the same job, because it found a "lesion" in a code-editor screenshot.
- **Concurrency was fixed with a queue, not more workers.** Under eight concurrent requests the home page took 32.1 s, because inference blocked the event loop. A second worker would have loaded a second ViT-L into 5 GiB. A single-slot inference queue on a worker thread, a 503 when the queue is full and a per-IP rate limit brought the home page to 0.36 s.
- **ONNX Runtime cut Stage 2's cold start** from 120–130 s to 29 s. Warm requests stayed at 4.1 s, which confirmed that loading, not inference, was the bottleneck. The ONNX path uses hand-written preprocessing, so an equality gate guards it: if it ever drifts, the service would be silently wrong.
- **Dependencies are pinned** because an unpinned upgrade was observed to shift predictions. With them pinned, two operating systems on two processor architectures return identical predictions, checked against stored outputs.
- **Continuous integration targets silent failures:** feature order, calibration constants, operating-point thresholds and the response contract. Those are the failures where the model keeps running, but wrongly.
- **Uploaded images are processed in memory and never stored.** There are no accounts and no database.

---

## 10. What is not claimed

A system is only safe to use if its limits are as explicit as its results. These statements are deliberately not made.

| Statement | Status |
|---|---|
| "Stage 1 at 99% times Stage 2 at 97% gives 96% end to end" | Assumption. Stage 2's 97% was never measured. |
| "Fine-tuning failed in Stage 1 because 393 positives are too few" | Interpretation. Not isolated. |
| "Fine-tuning beats a frozen backbone in Stage 2" | Not testable from this work. No frozen arm was run there. |
| "Capture mode leaks through the image" | Interpretation. No probe model was trained. |
| "It works on a phone in the field" | Not validated. Phone thresholds were set and reported on one public dataset. |
| "This lesion has an X% risk" (phone photograph) | Not supported. The phone result is a threshold transfer, not a calibration. |
| "The live Stage 2 is the 0.951 model" | No. Memory allows one of five folds online, and single-fold performance was not measured. |

Two structural caveats sit under every number.

The first is verification. Histopathology confirms only 0.27% of ISIC 2024 labels; the rest count as benign because they were never biopsied. On the confirmed subset, arm A scores 0.7283 [0.6920, 0.7630]. Neither number is the true one. The full set flatters the model with easy unbiopsied negatives, and the biopsied subset penalises it by keeping only suspicious lesions. The comparative findings, however, hold in both.

The second is sample size. Under Riley et al.'s criteria, a model with 1,035 features would need about 1.86 million lesions and 1,827 events; there are 393 events. That figure is an upper bound, because tree ensembles do not estimate one coefficient per feature. The tension is still recorded, not hidden.

---

## 11. Lessons

Seven rules came out of mistakes made during this project, and each one is now a habit.

1. **A paired comparison needs the interval of the difference.** Overlapping marginal intervals prove nothing.
2. **Before reporting "this adds nothing", check that it was actually measured.** The 416-unique-values bug taught this.
3. **Cross-fitted calibration does not preserve ranking.** The evaluation calibrator and the deployment calibrator are different objects.
4. **Predictions stack, representations do not.** A probability means the same thing in every fold; an embedding dimension does not.
5. **Deleting a shortcut from the feature list does not delete it.** Measure it.
6. **At 0.1% prevalence, do not report accuracy or Brier score as evidence.** A constant model looks excellent on both.
7. **Do not hide negative results, and do not invent a new hypothesis to rescue a dead one.** "Measured, and it is not there" is a result.

---

## 12. What comes next

The retrospective work has reached its limit: the remaining questions need data collected for the purpose. A follow-up research proposal has been prepared at Erciyes University for a multi-centre, prospective validation in dermatology clinics. In that study, the same lesions are imaged with more than one device, photographs carry a scale reference, and histopathology is the reference standard.

That design targets three open items in [section 10](#10-what-is-not-claimed):

- thresholds and calibration fitted on the deployment population, not on a public dataset;
- diameter measured from a scale reference in the frame, not typed in;
- end-to-end sensitivity of the two stages together.

One open item needs engineering rather than new data: measuring the single fold model that runs in production.

---

## Stack

| Area | Tools |
|---|---|
| Modelling | PyTorch, PanDerm ViT-L, LightGBM, scikit-learn, OpenCLIP, Ultralytics YOLO |
| Evaluation | patient-grouped cross-validation, paired bootstrap, calibration analysis, PROBAST+AI |
| Serving | FastAPI, Uvicorn, ONNX Runtime, Docker, GitHub Actions |
| Compute | Colab T4 for embeddings and fine-tuning; Apple Silicon for analysis; a single ARM core in production |
| Tracking | Weights & Biases |

## Data and credits

- **ISIC 2024 Challenge** and the SLICE-3D dataset (Kurtansky et al., *Scientific Data*, 2024); challenge report in *npj Digital Medicine* (2025).
- **PAD-UFES-20** (Pacheco et al., *Data in Brief*, 2020).
- **DERM12345** (Yilmaz et al., *Scientific Data*, 2024).
- **Derm7pt** (Kawahara et al., *IEEE Journal of Biomedical and Health Informatics*, 2019).
- **PanDerm** foundation model (Yan et al., *Nature Medicine*, 2025).
- **PROBAST+AI** (Moons et al., *BMJ*, 2025) and sample-size criteria by Riley et al. (*BMJ*, 2020).

Lesion images in the figures come from these datasets and remain subject to their licences.

## Author

**İlker Fındık**, Computer Engineering, Erciyes University. Computer vision and machine learning.

[LinkedIn](https://www.linkedin.com/in/ilker-f%C4%B1nd%C4%B1k-ab06742b6/) · [GitHub](https://github.com/Ilker-Findik) · [Kaggle](https://kaggle.com/ilkerfindik) · [Live demo](https://melanom.ilkerfindik.com)

<sub>This is a research prototype, not a medical device. It must not be used for medical decisions.</sub>
