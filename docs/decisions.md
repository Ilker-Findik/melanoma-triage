# Decision log

This log records the decisions that shaped the system, in a lightweight version of the [MADR](https://adr.github.io/madr/) format. Each record gives the context, the options I considered, the evidence that settled the choice, and what the choice costs. The **Confirmation** line says how the decision is enforced or checked, so it cannot erode silently.

All intervals are 95% intervals from a patient-grouped bootstrap. A difference between two models always carries the interval of the difference itself; the reason is explained in [evaluation.md](evaluation.md#paired-comparisons).

| # | Decision | Area |
|---|---|---|
| [D1](#d1-the-headline-metric-is-pauc-above-80-sensitivity) | The headline metric is pAUC above 80% sensitivity | evaluation |
| [D2](#d2-patients-not-lesions-are-the-unit-of-every-split) | Patients, not lesions, are the unit of every split | evaluation |
| [D3](#d3-stage-1-uses-a-frozen-backbone-and-gradient-boosted-trees) | Stage 1 uses a frozen backbone and gradient-boosted trees | modelling |
| [D4](#d4-stage-2-is-partially-fine-tuned) | Stage 2 is partially fine-tuned | modelling |
| [D5](#d5-four-clinical-fields-chosen-by-what-the-image-cannot-contain) | Four clinical fields, chosen by what the image cannot contain | modelling |
| [D6](#d6-two-stages-with-different-positive-classes) | Two stages, with different positive classes | system |
| [D7](#d7-platt-scaling-over-isotonic-regression) | Platt scaling over isotonic regression | calibration |
| [D8](#d8-separate-calibrators-for-evaluation-and-deployment) | Separate calibrators for evaluation and deployment | calibration |
| [D9](#d9-stage-1-answers-with-a-three-tier-decision-on-phone-scale-thresholds) | Stage 1 answers with a three-tier decision on phone-scale thresholds | product |
| [D10](#d10-the-lower-tier-sits-at-the-95-sensitivity-point) | The lower tier sits at the 95% sensitivity point | product |
| [D11](#d11-a-zero-shot-clip-gate-not-a-lesion-detector) | A zero-shot CLIP gate, not a lesion detector | serving |
| [D12](#d12-onnx-runtime-for-stage-2) | ONNX Runtime for Stage 2 | serving |
| [D13](#d13-no-int8-quantisation) | No INT8 quantisation | serving |
| [D14](#d14-one-inference-slot-behind-a-queue) | One inference slot behind a queue | serving |
| [D15](#d15-no-image-quality-gate-in-code) | No image-quality gate in code | product |
| [D16](#d16-pinned-dependencies-and-tests-for-silent-failures) | Pinned dependencies and tests for silent failures | serving |
| [D17](#d17-diameter-input-is-guarded-against-a-training-data-artefact) | Diameter input is guarded against a training-data artefact | product |
| [D18](#d18-a-dermatology-foundation-model-as-the-backbone) | A dermatology foundation model as the backbone | modelling |

---

## D1. The headline metric is pAUC above 80% sensitivity

**Context.** In ISIC 2024, 393 of 401,059 lesions are malignant (0.098%). A screening threshold that misses many cancers is never used, so only the high-sensitivity end of the ROC curve matters in practice.

**Options considered.**
1. Accuracy.
2. ROC-AUC.
3. pAUC above 80% sensitivity (pAUC@80; random ≈ 0.02, perfect = 0.20).
4. pAUC above 88% sensitivity (pAUC@88; perfect = 0.12), a stricter variant.

**Evidence.** Accuracy ranks a useless model first. A model that calls every lesion benign scores 99.902%. Our model at its 99% sensitivity operating point scores 57.11%, because it deliberately flags 43% of lesions for review. The Brier score fails the same way: a constant model that predicts the base rate scores 0.000979, ours 0.000956. ROC-AUC is informative but averages over low-sensitivity regions where nobody operates.

**Decision.** pAUC@80 is the headline, because it covers the operating region and it is the ISIC 2024 leaderboard metric. ROC-AUC is always reported alongside it. Newer runs also report pAUC@88.

**Consequences.**
- Good: models are compared where the product operates, and the result can be placed on the public leaderboard.
- Bad: with 393 positives, pAUC is noisy. Every comparison therefore needs a paired interval (D2, [evaluation](evaluation.md#paired-comparisons)).
- Bad: one claim depends on the metric. Arm A beats the device tabular baseline at pAUC@80 (+0.0114) and ROC-AUC (+0.0147), but not at pAUC@88 (+0.0100 [−0.0002, +0.0223]). The headline was softened to "at least as good as the device".

**Confirmation.** Accuracy and Brier score are not reported as evidence anywhere in the project. Threshold-dependent metrics appear only at named operating points.

---

## D2. Patients, not lesions, are the unit of every split

**Context.** ISIC 2024 has about 385 lesions per patient. Lesions of one patient share skin type, age, camera and capture session. A random split would put the same patient's lesions on both sides.

**Options considered.**
1. Random lesion-level K-fold.
2. Stratified group K-fold with the patient as the group.

**Evidence.** How much a random split would inflate the score was not measured. The decision rests on the data structure. The external test confirms the result: grouped cross-validation gave 0.1630 and the hidden Kaggle test 0.16359 on its public split.

**Decision.** `StratifiedGroupKFold`, 5 folds, seed 42, grouped by patient ID, in every experiment. Bootstraps resample patients, not lesions. Every arm uses the same folds, so differences between arms are paired.

**Consequences.**
- Good: the cross-validated estimate held on data I never saw.
- Bad: the effective sample is smaller, so intervals are wider. Subgroup tests lose power. For example, the sex gap at a 90% sensitivity target cannot be resolved.

**Confirmation.** A hard gate asserts fold and label agreement across the out-of-fold files of all arms (1.000) before any comparison is computed.

---

## D3. Stage 1 uses a frozen backbone and gradient-boosted trees

**Context.** Stage 1 has 393 positives, a 355M-parameter ViT-L, and one CPU core in production.

**Options considered.**
1. Frozen PanDerm ViT-L embeddings (1024-d) plus clinical columns, scored by LightGBM (arm A).
2. Partial fine-tuning with PanDerm's own recipe, shortened to 8 epochs, its 1-d output stacked with the clinical columns (arm C).
3. The same fine-tuning, with the 1024-d fine-tuned embedding stacked instead (arm C_fair), to remove the 1-d bottleneck.

**Evidence.**

| Arm | ROC-AUC | pAUC@80 | Paired difference to A |
|---|---|---|---|
| A, frozen | 0.9536 | 0.1630 | |
| C, fine-tuned, 1-d | 0.9086 | 0.1234 | −0.0399 [−0.0559, −0.0252] |
| C_fair, fine-tuned, 1024-d | 0.8501 | 0.0767 | −0.0856 [−0.1025, −0.0688] |
| no image at all | 0.8522 | 0.1078 | |

C_fair scored below the model that used no image. Useless features would leave it near that baseline, so these features actively misled the trees. The cause was diagnosed: cosine similarity between fold-mean embeddings is 0.9990–0.9999 for the frozen arm and 0.2808–0.3709 for C_fair. Five fold models had learned five unrelated embedding spaces, and one tree ensemble cannot stack them.

**Decision.** Frozen backbone. After two designs, the fine-tune arm was closed by the project owner's decision.

**Consequences.**
- Good: embeddings are computed once and cached, the trees retrain in minutes, and CPU serving is feasible.
- Good: a general lesson came out of the failure (see [what-failed.md](what-failed.md#3-fine-tuning-the-backbone-in-stage-1)).
- Bad: how much of the loss comes from fine-tuning itself, and how much from the stacking design, was not isolated. The cleanest test, frozen embedding alone against fine-tuned image alone, was not run.

**Confirmation.** LightGBM settings: 400 trees, learning rate 0.05, 31 leaves, column subsampling 0.3 because embedding dimensions are correlated, at least 50 samples per leaf to prevent leaves made of a handful of positives, and no class weighting.

---

## D4. Stage 2 is partially fine-tuned

**Context.** Stage 2 learns from about 60,000 dermoscopic images, 5,479 of them melanomas: fourteen times Stage 1's positives. The reason for keeping Stage 1 frozen was the data regime, and that reason does not hold here.

**Options considered.**
1. Frozen backbone and trees, as in Stage 1.
2. Partial fine-tuning with layer-wise learning-rate decay.

**Evidence.** Riley et al.'s sample-size criteria put the number of events needed for a 1,024-dimensional representation at 1,827. Stage 1 has 393; Stage 2 has 5,479, three times the requirement. The fine-tuned model scored 0.9308 [0.9238, 0.9362] in cross-validation and 0.9512 [0.9238, 0.9720] on an external cohort.

**Decision.** Partial fine-tuning: layer decay 0.65, learning rate 1e-4, 6 epochs, no class weighting. The settings were adapted from PanDerm's recipe, which was written for a 2,298-image dataset; here there is 25 times the data and 7 times the optimisation steps.

**Consequences.**
- Bad: no frozen arm was run in Stage 2, so "fine-tuning beats a frozen backbone here" is not claimed.
- Bad: the configured stochastic depth was silently overridden by a library default. It is recorded, not hidden.
- Good: Stage 2 is one end-to-end network, so Grad-CAM applies to it (README section 8).

**Confirmation.** External validation on DERM12345, with a hard gate that measured zero overlap with the training pool.

---

## D5. Four clinical fields, chosen by what the image cannot contain

**Context.** Three sources of non-image information were available: a 14-field patient questionnaire, hand-crafted ABCD morphometry from segmentation masks, and 33 numeric measurements from the 3D device.

**Options considered.**
1. The full questionnaire.
2. Morphometry (asymmetry, border, colour, diameter).
3. Device measurements.
4. A minimal set of age, sex, body site and diameter.

**Evidence.**
- The questionnaire leaked: whether the form was complete predicted malignancy better than the image (probe pAUC 0.1448).
- Morphometry added a real but small +0.0037 [+0.0008, +0.0070] against the embedding's +0.0289.
- Device measurements added nothing once the image was present: −0.0003 [−0.0054, +0.0040].
- Recorded diameter added +0.0198 [+0.0112, +0.0285] even with the image.
- Diameter cannot be recovered from an uncalibrated photograph. Even a perfect segmentation mask correlates with it at only ρ = 0.19 (p = 0.31).

**Decision.** Age, sex, body site and diameter, one-hot encoded into 11 columns. The design principle: **clinical fields supply what the image physically cannot contain; colour, asymmetry and border are already in the image, and the network extracts them better than hand-written features.**

**Consequences.**
- Good: the interface asks four questions and needs no device.
- Bad: diameter has to be typed or measured. Typed values exposed a training-data artefact (D17).
- Note: in Stage 2 the same fields added nothing (−0.0011 [−0.0031, +0.0011]). Diameter carries almost all of Stage 1's clinical signal, and the dermoscopy training pool has no diameter field.

**Confirmation.** Continuous integration checks the order of the 11 feature columns, because a silent reorder would keep the service running with wrong inputs.

---

## D6. Two stages, with different positive classes

**Context.** Screening everyone needs an input that anyone can produce. Grading a suspicious lesion benefits from a dermatoscope, which needs a device and trained hands.

**Options considered.**
1. One model on phone photographs for everything.
2. One model on dermoscopy for everything.
3. Stage 1 on phone photographs for everyone, Stage 2 on dermoscopy for the flagged slice.

**Evidence.** In Derm7pt, the same lesions have both a clinical photograph and a dermoscopic image. On the 834 lesions with both, dermoscopy beats the photograph by +0.1354 ROC-AUC [+0.0982, +0.1716]. The camera is the only thing that changes.

**Decision.** Two stages. Stage 1's positive class is any malignancy (melanoma, basal cell and squamous cell carcinoma). Stage 2's positive class is melanoma only, because melanoma drives urgent referral.

**Consequences.**
- Good: the dermatoscope's added information is spent on an enriched slice. At its 99% point, Stage 1 hands on 43% of lesions.
- Bad: the end-to-end sensitivity of the two stages together was never measured. "99% times 97%" is an assumption.
- A correction worth recording: the first draft of Stage 2 dropped carcinomas from evaluation as "easy negatives". It was corrected, because Stage 1 flags carcinomas in deployment, so Stage 2 will see them. Evaluating without them would not represent deployment.

**Confirmation.** The easy-negative objection was measured. Restricting the negatives to naevi alone raised the score, from 0.9319 to 0.9340.

---

## D7. Platt scaling over isotonic regression

**Context.** The raw probabilities were unusable. LightGBM was trained without class weights at 0.098% prevalence, and it under-predicted prevalence 11.4-fold. The calibration slope was 0.7788 [0.7447, 0.8103]; its interval excludes 1, so the miscalibration is real.

**Options considered.**
1. Ship raw scores.
2. Platt scaling.
3. Isotonic regression.

**Evidence.** Cross-fitted on out-of-fold predictions:

| Version | Slope | ECE | ROC-AUC | pAUC@80 |
|---|---|---|---|---|
| raw | 0.7788 [0.7447, 0.8103] | 0.000895 | 0.9536 | 0.1630 |
| Platt | 0.9816 [0.9565, 1.0114] | 0.000136 | 0.9526 | 0.1622 |
| isotonic | 0.9760 [0.9464, 1.0112] | 0.000064 | 0.9496 | 0.1597 |

Isotonic regression calibrates slightly better, but its step function creates ties and costs ranking quality. Platt's optimism was also measured: the cross-fitted slope (0.9816) and the in-sample slope (0.9810) are almost equal, so two parameters do not overfit 393 positives.

**Decision.** Platt scaling, because the product is a ranking and isotonic regression damages it.

**Consequences.**
- Good: a monotone, two-parameter map.
- Bad: one global map does not fit every subgroup. Head and neck risk is understated 1.61-fold, and "3D: white" images 1.28-fold. Subgroup calibrators were not built; head and neck has 78 positives, so its interval would be wide.

**Confirmation.** The calibration constants are checked in continuous integration.

---

## D8. Separate calibrators for evaluation and deployment

**Context.** The calibration script carried a hard gate: "Platt is strictly increasing, so the operating points do not change." The gate returned **False**.

**Evidence.** The gate was right and the expectation was wrong. Cross-fitted calibration fits one map per fold, five in total, and their union is not monotone. Fold slopes ranged from 0.638 to 0.839 and intercepts from −0.03 to +2.06. The five maps moved the operating points by 6.0 lesions per patient.

**Options considered.**
1. Deploy the cross-fitted maps.
2. Use cross-fitting only to evaluate calibration, and fit one global map for deployment.

**Decision.** Two objects with two jobs. The cross-fitted calibrator *evaluates*; it has five maps and cannot be deployed. The global calibrator *serves*; it is one map. The gate moved to the global map and returned True, and the operating-point table was preserved exactly.

**Consequences.**
- Good: the deployed ranking is identical to the evaluated ranking.
- Bad: the fold-to-fold differences in scale weaken cross-fitting's own assumption, so the reported calibration may carry some optimism. The source of those differences was not investigated.

**Confirmation.** The gate "global calibrator is strictly increasing and the operating points are unchanged" runs in the calibration script.

---

## D9. Stage 1 answers with a three-tier decision on phone-scale thresholds

**Context.** A user reported that "whatever I upload gets 6 or 7 out of 10, even plain skin". Three explanations were measured.

**Evidence.**
1. **A biased score function: refuted.** On the 401,059 device lesions the median score is 3, and benign lesions in the training domain score 2 to 4.
2. **A cliff in diameter: confirmed, and caused by a training-data artefact** (D17).
3. **Domain shift: confirmed, and dominant.** The median calibrated probability of a benign lesion is 0.0171% on device images and 0.8857% on phone photographs, a 52-fold shift. The 95% sensitivity threshold chosen on device images flags 100% of phone photographs. The ranking survives: ROC-AUC on phone photographs is 0.8455 [0.8284, 0.8605].

**Options considered.**
1. Keep the 1-to-10 score and five risk bands.
2. Re-calibrate on phone photographs.
3. Re-measure only the thresholds on phone photographs, and answer with a decision.

**Decision.** The 1-to-10 score and the five risk bands were removed from Stage 1. A three-tier decision replaced them, with thresholds measured on the phone photographs of PAD-UFES-20: the lower threshold at the 95% sensitivity point (0.859%), the upper at the 70% point (2.301%). Re-calibration was not possible, because the phone dataset is 47.4% malignant and is not the deployment population. Stage 2 keeps its 1-to-10 score, by the project owner's decision, because its input type matches its training data and it has its own calibrator.

**Consequences.**
- Good: the two plain-skin photographs that had scored 6 and 7 out of 10 now land in the bottom tier.
- Bad: this is a threshold transfer, not a calibration. "This lesion has an X% risk" still cannot be said for a phone photograph.
- Bad: the thresholds were chosen and reported on the same dataset, and it has only 52 melanomas.

**Confirmation.** Continuous integration checks the operating-point thresholds and the response contract.

---

## D10. The lower tier sits at the 95% sensitivity point

**Context.** The lower threshold decides which lesions are "not flagged as a priority". Missing a melanoma costs far more than an extra referral.

**Options considered.**
1. The 90% sensitivity point.
2. The 95% sensitivity point.
3. The point that maximises Youden's J (threshold 1.667%, sensitivity 81.4%).

**Evidence.** Melanomas left in the bottom tier: 8 of 52 at the 90% point, 5 at the 95% point, 15 at Youden's J. Moving from 90% to 95% raises melanoma capture from 84.6% to 90.4% [82.6, 98.1]. It costs ordinary moles: the share left in the bottom tier falls from 79.4% to 69.1%.

**Decision.** 95%. Youden's J was rejected, because it weighs a missed cancer and an unnecessary referral equally.

**Consequences.**
- Good: fewer melanomas left behind.
- Bad: more benign moles are referred.
- The bottom tier still holds 55 of 1,085 cancers and 5 of 52 melanomas. It is therefore labelled "Not flagged as a priority", never "no need to see a doctor", and the interface says that it does not mean the spot is harmless.

**Confirmation.** The wording lives in the interface text and is covered by the response-contract test.

---

## D11. A zero-shot CLIP gate, not a lesion detector

**Context.** A meme collage uploaded to the live service received 8 out of 10, "medium-high risk" (raw score 0.5190, calibrated 39.01%). The model was not uncertain outside its domain; it was confidently wrong.

**Options considered.**
1. A YOLO lesion detector, already trained in the first phase of the project.
2. CLIP ViT-B-32, zero-shot, with skin prompts.
3. No gate.

**Evidence.**
- YOLO reported a lesion in a code-editor screenshot with 0.40 confidence, and found nothing at all in the collage. On dermoscopic images it missed 3 of 12 lesions.
- CLIP, on 32 lesions and 14 unrelated images: the lowest lesion scored 98.0%, the highest unrelated image 4.7%. Moving the threshold by 25% flips no example.
- Cost: CLIP alone takes 358 ms on the production core, CLIP with YOLO 2,150 ms. Container memory rose from 2.895 to 3.426 GiB. No new dependency was needed, because the CLIP library was already present for PanDerm.

**Decision.** CLIP is a gate in both stages: a failing request returns HTTP 422. YOLO is kept only as a non-blocking warning in Stage 1.

**Consequences.**
- Good: the collage is refused in both stages, and legitimate lesions still pass.
- Measured later: on 2,298 real phone photographs of lesions, the gate refused 8 (0.35%).
- Bad: borderline inputs were not tested: tattoos, hair, nails, animal skin.
- Note: this does not contradict D15. D15 is about image *quality*; this gate is about the *domain*.

**Confirmation.** Verified on the live service: the collage returns 422 at both stages, and a legitimate lesion returns the same score as the local model.

---

## D12. ONNX Runtime for Stage 2

**Context.** Stage 2's first request took 120–130 s on the production core.

**Evidence.** With ONNX Runtime the cold start fell to 29.0 s. Warm requests stayed at 4.1 s, which shows that loading, not inference, was the bottleneck. On 12 images the outputs matched PyTorch exactly (difference 0.0000). Memory rose from 3.43 to 4.30 GiB, 86% of the 5 GiB limit.

**Decision.** ONNX Runtime. The export runs while the image is built, and the PyTorch weights are deleted only after a numerical equality check passes. Stage 2 stays lazily loaded because of the memory cost.

**Consequences.**
- Good: most of the speed comes from never constructing the PyTorch model class at all.
- Bad: the ONNX path reimplements preprocessing by hand. If that copy drifts, the service would be silently wrong, so an equality gate guards it.
- Bad: only one of the five folds fits in memory online.

**Confirmation.** The build-time numerical check, and an equality gate on preprocessing (difference 0.00e+00).

---

## D13. No INT8 quantisation

**Context.** INT8 quantisation promised faster Stage 2 inference.

**Evidence.** On 1,500 dermoscopic images, ROC-AUC went from 0.9495 to 0.9489, a difference of −0.0006 [−0.0016, +0.0004] that includes zero. Latency fell from 200 to 119 ms. **The risk tier shown to the user changed for 3.7% of images.**

**Decision.** Rejected. Inference was not the bottleneck (D12), and a changed tier is a degradation that the aggregate metric cannot see. ROC-AUC measures a ranking over a population; a user sees one tier for one lesion.

**Consequences.**
- Good: what users see matches the validated model.
- Bad: 81 ms per request left on the table.

**Confirmation.** The tier-agreement measurement is part of the quantisation record and would have to be repeated for any future compression.

---

## D14. One inference slot behind a queue

**Context.** The first version called the model directly inside the request handlers. The event loop blocked, and under load even the home page stopped responding: with eight concurrent requests it took 32.1 s.

**Options considered.**
1. More workers.
2. One inference slot on a worker thread, behind a queue.

**Evidence.** A second worker means a second ViT-L in a 5 GiB container that is already at 86% with Stage 2 loaded (D12).

**Decision.** A single-slot inference queue. The model runs on a worker thread so the event loop stays free. A full queue returns HTTP 503, and each IP address is rate-limited.

**Consequences.**
- Good: with eight concurrent requests the home page now answers in 0.36 s.
- Bad: throughput is one inference at a time. Under heavy load users get an honest 503 instead of an indefinite wait.

**Confirmation.** The eight-request load test, re-run after the change.

---

## D15. No image-quality gate in code

**Context.** Light is the dominant failure mode (README section 7.1). Severe darkening cuts ROC-AUC by 0.1366 and pAUC by 56.3%. A 1.6× brightening costs more than a 0.5× darkening, because saturated pixels cannot be recovered.

**Options considered.**
1. A low-light or quality gate that refuses poor images.
2. A fallback to the clinical fields alone when the image is poor.
3. A condition of use.

**Evidence.** Under severe darkening, the image model scored 0.8161 and the no-image model 0.8511 on the same rows. That comparison has no paired interval, and both numbers are weak, so a fallback would not rescue these cases.

**Decision.** Taken by the project owner: the mitigation moved from code to a condition of use. Good lighting and an uncompressed photograph are written requirements in the interface guide and the model card.

**Consequences.**
- Bad: a poorly lit photograph is still scored.
- Bad: the paired interval for "degraded image against no image" was not computed. The script is ready and the embeddings are cached.

**Confirmation.** The capture guidance in the interface: "Centre the spot, shoot close up in good light."

---

## D16. Pinned dependencies and tests for silent failures

**Context.** An unpinned library upgrade was observed to shift predictions.

**Decision.** Every dependency version is pinned. Continuous integration runs on every commit and targets the failures that are *silent*: the order of features, the calibration constants, the operating-point thresholds and the response contract.

**Evidence.** With versions pinned, two operating systems on two processor architectures return the same prediction for the same lesion. The container's drift against stored predictions is 0.00.

**Consequences.**
- Good: a failure in which the model keeps running, but wrongly, is caught by a test. One such failure was found during development, which is why the suite exists.
- Bad: upgrades are deliberate work, not a routine bump.

**Confirmation.** The CI suite and the drift check against stored predictions.

---

## D17. Diameter input is guarded against a training-data artefact

**Context.** Re-measuring the phone thresholds (D9) showed that one millimetre of typed diameter moved the prediction more than the image did.

**Evidence.** Recorded diameter and malignancy have a U-shaped relationship in the training data, and its left arm is an artefact.

| Recorded diameter | Lesions | Malignancy rate | Relative to base rate |
|---|---|---|---|
| 0–1.5 mm | 886 | 5.19% | 53× |
| 1.5–2.0 mm | 1,192 | 2.85% | 29× |
| 2.0–2.5 mm | 2,485 | 0.85% | 8.6× |
| 2.5–3.0 mm | 127,166 | 0.016% | 0.2× |

Lesions below 2.5 mm are 1.1% of the data but carry 26% of the malignancies. Half a millimetre cannot change cancer risk fifty-fold. The likely explanation is recording: when the device could not measure, or the record was wrong, a small diameter was written down. On the same image, typing 2 mm instead of 3 mm raised the calibrated probability 23-fold. Leaving the field empty behaved exactly like typing 1 mm.

**Decision.** An empty field takes the training median (3.37 mm), with a notice. Values below 2.5 mm are raised to 2.5 mm, with a warning.

**Consequences.**
- Good: the 2 mm to 3 mm step now moves the prediction 1.37-fold instead of 23-fold.
- Bad: genuinely tiny lesions are treated as 2.5 mm. The training data cannot tell them apart from recording errors.

**Confirmation.** A measured before-and-after on the same image, and a warning in every response where the guard applies.

---

## D18. A dermatology foundation model as the backbone

**Context.** The image backbone had to work frozen, on phone-quality images, with few positives.

**Options considered.**
1. DINOv2, a general-purpose self-supervised vision model.
2. PanDerm, a foundation model pretrained on dermatology images.

**Evidence.** On PAD-UFES-20 phone photographs, a linear probe on PanDerm embeddings reached pAUC 0.125 against DINOv2's 0.109. PanDerm was ahead in every one of the 25 fold evaluations.

**Decision.** PanDerm ViT-L, for both stages.

**Consequences.**
- Good: a domain-pretrained representation that works frozen (D3).
- Bad: a 355M-parameter model on one CPU core sets the latency floor: Stage 1's median response is 4.0 s on the production machine.

**Confirmation.** Both stages and all three Stage 1 arms share the same backbone, so every comparison in the project holds the backbone fixed.
