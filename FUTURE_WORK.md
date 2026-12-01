# Future Work: Adaptive-Precision Face Verification

This document records limitations and next steps after the current hybrid
LFW/XQLFW implementation. It separates completed functionality from claims
that still require additional evidence.

## Current project boundary

The current implementation compares a pretrained FP32 ArcFace-R50 model with
its post-training static INT8 ONNX version. INT8 handles every pair first, and
multiple schedulers selectively recheck risky pairs with FP32. The implemented
policies include fixed-margin, random, quality-only, learned disagreement,
budgeted asymmetric-risk, and empirical alpha-controlled policies.

Attack detection, spoof detection, quantization-aware training, formal
future-data risk guarantees, and target-device energy measurements remain
outside the current evidence base.

## 1. Quantization-aware fine-tuning

Quantization-aware training (QAT) simulates INT8 rounding during training so
the model can learn to compensate for quantization error:

```text
Pretrained FP32 model
        ↓
Quantization-aware fine-tuning
        ↓
Accuracy-optimized INT8 model
```

This could improve INT8 embedding quality, but it requires identity-labeled
training data, an appropriate face-recognition loss, additional compute, and
a carefully controlled FP32 baseline.

The current project therefore uses post-training static quantization:

> This project uses post-training static quantization to preserve a controlled
> comparison between FP32 and INT8 inference. Quantization-aware fine-tuning
> could potentially improve INT8 accuracy but is outside the current scope.

## 2. Training an INT8 model from scratch

Training a face-recognition model from scratch with low-precision weights would
require:

- A large identity-labeled face dataset.
- Face-recognition loss and identity-balanced sampling.
- A stable low-precision training pipeline.
- Extensive compute and validation.
- A separate FP32 training baseline.

It is not automatically better than post-training quantization. It is a
different experiment and would make it harder to isolate the effect of
quantization. It should only be attempted later if the project has enough
training data and compute.

## 3. Risk-aware adaptive-precision scheduler

The current implementation includes a lightweight scheduler that estimates the
probability that an INT8 decision will disagree with FP32:

\[
P(\text{INT8 disagrees with FP32}\mid x)
\]

Possible inexpensive inputs include:

- Distance between the INT8 score and its decision threshold.
- Face quality, blur, pose, illumination, and occlusion.
- Face-detector confidence.
- Embedding norm or embedding stability.
- Quantization-sensitivity indicators.

The scheduler could minimize expected computation while enforcing a maximum
disagreement risk:

\[
\min_g E[c_8 + g(x)c_{32}]
\]

subject to:

\[
P(\text{INT8 decision differs from FP32 decision}) \leq \epsilon.
\]

Those comparisons are implemented in `hybrid_experiment.py`. Future work should
test stronger learned routers, calibration methods, and published quality-aware
or selective-inference baselines.

## 4. Stronger evaluation and statistical testing

A future conference-oriented study should evaluate more difficult conditions:

- Additional datasets such as CFP-FP and AgeDB.
- Cross-pose, blur, low-quality, and illumination stress tests.
- Cross-dataset and distribution-shift evaluation.
- TAR and FAR at operational security points, not accuracy alone.
- Held-out calibration of disagreement risk.
- Confidence intervals and paired statistical significance tests. The current
  code exports descriptive bootstrap intervals, but a paper should additionally
  report an appropriate paired test and effect size.

LFW should remain a reproducibility baseline, but conclusions should not be
generalized from LFW alone.

## 5. Deployment measurements

The current measurements are CPU-specific. Future work should measure:

- End-to-end latency, including preprocessing and face alignment.
- Throughput and peak memory.
- Energy per verification.
- Mobile, Jetson, or other embedded-device performance.
- Accuracy and latency with realistic batches and concurrent requests.

The INT8 and FP32 models should be benchmarked on the same hardware and under
the same execution conditions.

## 6. Attack and spoof detection

The attack/spoof component from the original proposal is not part of the
current project. If restored in a later phase, it should be evaluated as a
separate security module with appropriate presentation-attack datasets and
metrics such as APCER, BPCER, and ACER.

It should not be described as being implemented by the current margin gate:
the margin gate identifies uncertain verification scores; it does not detect
spoofing or adversarial attacks.

## Recommended next steps

1. Inspect the completed XQLFW results and confidence intervals.
2. Add paired statistical tests and multiple-seed repetitions.
3. Add calibration-size, cost-weight, and quantization-method ablations.
4. Measure end-to-end latency on a defined target device.
5. Investigate quantization-aware fine-tuning.
6. Add attack/spoof detection only if it remains part of the final research
   question.

## Intended future-paper contribution

A stronger paper should establish whether the calibrated risk-aware scheduler
can reduce computation while maintaining a specified disagreement or security
constraint across multiple datasets and hardware platforms, with formal claim
boundaries and paired statistical evidence.
