# Serving

This document describes how the two models run as a live service, and why each piece is built the way it is. The constraint behind every choice is the hardware: one ARM CPU core, no GPU, and a 5 GiB memory limit. Latency and memory figures were measured on that production machine, not on a development laptop.

## Contents

- [The request path](#the-request-path)
- [The response contract](#the-response-contract)
- [Latency and memory](#latency-and-memory)
- [Decisions made under the constraint](#decisions-made-under-the-constraint)
- [Reproducibility and silent failures](#reproducibility-and-silent-failures)
- [Privacy](#privacy)
- [Known gaps](#known-gaps)

---

## The request path

A request passes three checks before any model scores it. Each check exists because its absence produced a measured failure.

```mermaid
flowchart LR
    U["Upload"] --> K{"Out-of-domain gate<br/>CLIP ViT-B-32"}
    K -->|not skin| R422["HTTP 422"]
    K -->|skin| Q{"Inference queue<br/>one slot"}
    Q -->|full| R503["HTTP 503"]
    Q --> M1["Stage 1<br/>frozen ViT-L + LightGBM<br/>Platt + three tiers"]
    Q --> M2["Stage 2<br/>fine-tuned ViT-L<br/>ONNX Runtime"]
    M1 --> J["JSON response"]
    M2 --> J
```

1. **The out-of-domain gate** refuses anything that is not a skin photograph, with HTTP 422. It runs on upload, before the user can submit, and again on the server.
2. **The queue** holds one inference at a time on a worker thread, so the event loop stays free. A full queue returns HTTP 503. Each IP address is rate-limited.
3. **The models** run only after both checks pass. In Stage 1, a YOLO detector also runs, but only to show a non-blocking hint such as "Spot detected".

---

## The response contract

The two stages return different things, because they answer different questions with different evidence behind them.

**Stage 1 answers with a decision.** The main field is a three-tier referral decision: "Not flagged as a priority", "A dermatologist check is recommended", or "A dermatologist check is a priority". The thresholds were measured on phone photographs ([D9](decisions.md#d9-stage-1-answers-with-a-three-tier-decision-on-phone-scale-thresholds)). The response also carries the calibrated probability, a triage percentile, the operating point, the spread across the five fold models, warnings and the model version. The interface shows these only under "Technical details". The raw model score is never returned.

**Stage 2 answers with a grade.** It returns a 1-to-10 risk score, a risk band, the raw score, a calibrated probability, the population that calibrator was fitted on, a percentile on an external reference distribution, the operating point, the fold spread, the number of folds loaded, warnings and the model version.

**Each response states its own limits.** The bottom tier of Stage 1 carries a note that it is not a rule-out. Stage 2's response says that its calibrator assumes a population with 9.1% melanoma prevalence, that on an external cohort with 3.24% prevalence the same calibrator overstated risk 2.3-fold, and that the live service runs one of five folds.

---

## Latency and memory

The latency floor is set by the backbone: a 355M-parameter vision transformer on one CPU core.

| Measurement | Value |
|---|---|
| Stage 1, median response | 4.0 s |
| Out-of-domain gate alone | 358 ms |
| Gate with the YOLO hint | 2,150 ms |
| Stage 2, first request (PyTorch) | 120–130 s |
| Stage 2, first request (ONNX Runtime) | 29.0 s |
| Stage 2, later requests | 4.1 s |
| Container memory, before Stage 2 loads | 3.43 GiB |
| Container memory with Stage 2 loaded | 4.30 GiB (86% of the limit) |
| Home page under eight concurrent requests, before the queue | 32.1 s |
| Home page under eight concurrent requests, after the queue | 0.36 s |

Stage 2 loads lazily, on its first request. The reason is memory: with it loaded, the container sits at 86% of its limit.

---

## Decisions made under the constraint

The serving decisions have full records in the [decision log](decisions.md). In short:

| Decision | Record | Deciding measurement |
|---|---|---|
| CLIP gate, not a YOLO detector | [D11](decisions.md#d11-a-zero-shot-clip-gate-not-a-lesion-detector) | a 93-point gap between lesions and unrelated images; YOLO saw a lesion in a code-editor screenshot |
| ONNX Runtime for Stage 2 | [D12](decisions.md#d12-onnx-runtime-for-stage-2) | cold start from 120–130 s to 29 s, with identical outputs |
| No INT8 | [D13](decisions.md#d13-no-int8-quantisation) | the user-visible tier changed for 3.7% of images |
| One slot and a queue | [D14](decisions.md#d14-one-inference-slot-behind-a-queue) | a second worker means a second ViT-L in 5 GiB |
| No image-quality gate | [D15](decisions.md#d15-no-image-quality-gate-in-code) | in severe low light, the fallback was weak too |
| Pinned dependencies | [D16](decisions.md#d16-pinned-dependencies-and-tests-for-silent-failures) | an unpinned upgrade shifted predictions |

Two of these show the same pattern. ONNX Runtime and INT8 were both faster. The first was adopted because its outputs were identical; the second was rejected because what the user sees changed. Speed was never the deciding criterion on its own.

---

## Reproducibility and silent failures

The most dangerous failure in a deployed model is the one where it keeps running, but wrongly. The service is built to catch that kind first.

- **Pinned versions.** Every dependency version is pinned, because an unpinned upgrade was observed to shift predictions. With the versions pinned, two operating systems on two processor architectures return the same prediction for the same lesion. The container's drift against stored predictions is 0.00.
- **Continuous integration.** Tests run on every commit and target the silent failures: the order of the feature columns, the calibration constants, the operating-point thresholds and the response contract. The suite exists because one such failure was found during development.
- **Build-time checks.** The ONNX export runs while the container image is built. The original weights are deleted only after a numerical equality check passes.
- **A guarded copy.** The ONNX path reimplements preprocessing by hand, so an equality gate compares it with the original (difference 0.00e+00). If that copy ever drifted, the service would be silently wrong.
- **A live check.** After deployment, the meme collage that started the out-of-domain work returns HTTP 422 at both stages, and a legitimate lesion returns the same score as the local model.

---

## Privacy

The service keeps nothing. Uploaded images are processed in memory and never stored. There are no accounts, no database and no personal data. The screenshots in this repository use images from public research datasets, or the project's own figures.

---

## Known gaps

These gaps are known, recorded and not yet closed.

1. **The live Stage 2 is not the validated model.** Memory allows one of the five fold models online. The reported external ROC-AUC of 0.951 is the five-fold ensemble's, and single-fold performance was not measured.
2. **The gate's edge cases are untested.** Tattoos, hair, nails and animal skin were not tried. The false refusal rate on real lesions was measured once: 8 of 2,298 phone photographs (0.35%).
3. **Throughput is one inference at a time.** Under heavy load, users receive an honest 503 instead of waiting indefinitely.
