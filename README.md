# Adaptive-Precision Face Verification

This repository contains a complete research prototype for risk-aware,
adaptive-precision face verification. The system uses a fast INT8 model for
every verification pair and selectively rechecks only high-risk pairs with the
original FP32 model.

Demo: [Link](https://drive.google.com/file/d/1fWDfIFubyowjIW_uk5t9m6DCihi7MNq9/view?usp=drive_link)

The central research question is:

> Can a calibrated scheduler preserve FP32 face-verification decisions while
> using substantially less FP32 computation than an always-FP32 system?

The current implementation evaluates this question on LFW and XQLFW using a
pretrained ArcFace-style ONNX model, post-training static INT8 quantization,
leakage-aware calibration, multiple scheduler baselines, and held-out
diagnostics.

This repository is an experimental research package. It does not claim that
the current implementation is a formally certified biometric security system,
an adversarial-attack detector, or a guarantee of journal acceptance.

## What is implemented

### 1. FP32 and post-training static INT8 inference

- Loads a pretrained `w600k_r50.onnx` FP32 face-recognition model.
- Converts the model to a post-training static INT8 ONNX model.
- Uses the same model architecture and weights as the FP32 reference so the
  experiment isolates precision effects.
- Records model and quantization provenance in `meta.json` and
  `quant_report.json`.
- Reuses a validated frozen INT8 model for XQLFW evaluation rather than
  recalibrating on the XQLFW test pairs.

### 2. Separate quantization calibration data

INT8 activation ranges are calibrated with a separate CFP-FF binary file,
`cfp_ff.bin`, rather than with evaluation pairs. This prevents the LFW or
XQLFW evaluation images from being reused for INT8 activation calibration.

The notebook expects this Drive layout:

```text
My Drive/CS228/
├── w600k_r50.onnx
├── lfw.bin
└── cfp_ff.bin
```

The model and dataset binaries are intentionally not committed to GitHub.
They can be large, have separate distribution terms, and should be obtained
from their original sources or from the project's authorized local copies.

### 3. Leakage-aware evaluation splits

For the LFW run, the code supports an image-disjoint quantization holdout and
separate evaluation calibration/test folds. Evaluation images are not reused
for INT8 activation calibration when the external CFP-FF calibration file is
provided.

Within each evaluation fold:

1. FP32 and INT8 operating thresholds are calibrated using the calibration
   portion at the configured FAR target.
2. The scheduler-estimator portion is separated from the policy-calibration
   portion.
3. The scheduler is trained on the estimator portion.
4. Escalation cutoffs are selected on the policy portion.
5. The test portion is used only for final evaluation.

The test fold is not used to train the scheduler or select its operating
threshold.

### 4. Hybrid INT8-to-FP32 inference

At deployment time, the intended path is:

```text
Input pair
    ↓
INT8 score for every pair
    ↓
Scheduler estimates disagreement/risk
    ├── low risk  → keep INT8 decision
    └── high risk → re-run pair with FP32
```

The reported escalation rate is the fraction of verification pairs sent to
FP32. Since each pair contains two images, pair-level escalation is the main
operational accounting unit.

### 5. Scheduler policies

The experiment compares the following policies:

- **FP32 reference** — runs every pair with FP32.
- **INT8 only** — runs no FP32 rechecks.
- **Fixed-margin two-tier scheduler** — rechecks pairs whose INT8 score is
  close to the INT8 decision threshold.
- **Random escalation** — escalates the same approximate amount of work at
  random and provides a compute-matched control.
- **Quality-only scheduler** — uses inexpensive image-quality features without
  the learned INT8/FP32 disagreement signal.
- **Learned disagreement scheduler** — predicts whether the INT8 and FP32
  decisions will disagree.
- **Risk-controlled budget scheduler** — ranks pairs by predicted asymmetric
  disagreement cost and operates at requested escalation budgets.
- **Risk-controlled alpha scheduler** — selects an empirical risk cutoff for a
  configured residual-risk target.

The default escalation budgets are:

```text
0.5%, 1%, 2%, 5%, 10%, 20%
```

### 6. Learned scheduler features

The scheduler does not retrain the face-recognition network. It is a lightweight
logistic-regression gate trained from held-out calibration data.

Features available before FP32 escalation include:

- image brightness;
- image contrast;
- image sharpness;
- saturation/clipping statistics;
- quality difference between the two images;
- average pixel difference between the pair;
- INT8 similarity score;
- distance between the INT8 score and its decision threshold;
- INT8 accept/reject decision.

The training target is whether the INT8 decision disagrees with the FP32
decision. A second directional model estimates asymmetric risk separately for:

- INT8 accept / FP32 reject, which is treated as a high-cost false accept;
- INT8 reject / FP32 accept, which is treated as a lower-cost false reject.

The default costs are:

```text
false-accept cost = 100
false-reject cost = 1
```

These values are an explicit security-oriented operating choice, not a learned
property of the face model.

### 7. LFW and XQLFW protocols

The package supports:

- LFW evaluation;
- official XQLFW evaluation;
- official 10-fold mode;
- balanced random smoke-test subsets;
- separate frozen INT8-model evaluation on XQLFW.

XQLFW is important because it contains substantial cross-quality variation and
is more challenging than standard LFW. LFW is retained as a familiar
reproducibility baseline, but conclusions should not rely on LFW alone.

### 8. Metrics and diagnostics

The experiment exports:

- accuracy;
- TAR/true-accept rate;
- FAR/false-accept rate;
- agreement with the FP32 reference;
- escalation rate;
- corrected INT8 errors;
- introduced scheduler errors;
- net accuracy gain relative to INT8;
- estimated latency and speedup;
- fold means and standard deviations;
- bootstrap intervals across folds;
- disagreement calibration error;
- disagreement Brier score;
- directional-risk calibration error;
- directional-risk Brier score;
- held-out residual risk;
- threshold values and calibration FAR;
- score-difference summaries;
- tradeoff plots.

The risk diagnostics are empirical held-out checks. They should not be
described as a formal distribution-free guarantee without a separate proof and
validation of the required assumptions.

## Repository contents

```text
.
├── biometric_security_updated.ipynb       # Recommended Colab notebook
├── leakage_free_experiment.py             # Core loading, quantization, and metrics
├── hybrid_experiment.py                   # LFW/XQLFW hybrid evaluation runner
├── leakage_free_experiment.ipynb          # Earlier LFW-only notebook
├── NOTEBOOK_RUN_INSTRUCTIONS.md            # Colab instructions
├── requirements.txt                        # Python dependencies
├── report_notes.md                         # Quantization design notes
├── FUTURE_WORK.md                          # Limitations and next experiments
└── slides/Final_Slides.pptx                # Project presentation
```

The recommended entry point is `biometric_security_updated.ipynb`. It embeds
the current Python scripts into the Colab runtime, so the notebook is
self-contained and does not require a local clone during execution.

## Google Colab quick start

### 1. Upload the required files to Google Drive

Create this folder:

```text
My Drive/CS228/
```

Place these three files inside it:

```text
w600k_r50.onnx
lfw.bin
cfp_ff.bin
```

The notebook downloads the XQLFW data into `CS228/data_xqlfw/` when the XQLFW
cell runs. Do not commit the XQLFW archive or extracted evaluation images to
this repository.

### 2. Open the notebook

Open `biometric_security_updated.ipynb`. The notebook mounts Drive, creates a
temporary `/content/hybrid_project` workspace, and writes the current
experiment scripts there.

### 3. Run a smoke test

In the configuration cell, use:

```python
RUN_MODE = 'smoke'
```

Then run the notebook cells in order. The smoke test uses a small LFW subset
and a small XQLFW subset to verify paths, quantization, model execution, and
result export.

### 4. Run the full experiment

After the smoke test succeeds, change only the configuration value to:

```python
RUN_MODE = 'full'
```

Rerun the configuration cell, the LFW evaluation cell, the XQLFW evaluation
cell, and the analysis cell. If the Colab runtime was restarted, rerun the
notebook from the beginning.

The full run can take hours on CPU-based Colab because both FP32 and INT8
models must be evaluated. Results are written to Drive so they survive a
runtime reset.

## Command-line usage

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the publication-oriented LFW protocol with separate CFP-FF calibration:

```bash
python hybrid_experiment.py \
  --dataset lfw \
  --protocol official_10fold \
  --fp32-model models/w600k_r50.onnx \
  --lfw-bin data/lfw.bin \
  --quant-calibration-bin calibration_data/cfp_ff.bin \
  --output-dir results_hybrid_lfw
```

Run XQLFW using the frozen INT8 model produced by the LFW run:

```bash
python hybrid_experiment.py \
  --dataset xqlfw \
  --protocol official_10fold \
  --fp32-model models/w600k_r50.onnx \
  --int8-model results_hybrid_lfw/w600k_r50_int8.onnx \
  --download-xqlfw-dir data_xqlfw \
  --output-dir results_hybrid_xqlfw
```

For a smoke run, add `--n-pairs 600` for LFW or
`--smoke-pairs-per-class-per-fold 10` for XQLFW.

## Output files

Each hybrid output directory contains most or all of the following:

```text
w600k_r50_int8.onnx          # frozen INT8 model when generated
quant_report.json             # quantization provenance and details
scores.npz                    # FP32/INT8 scores and labels
all_splits.csv                # every system on every fold
summary_mean.csv              # mean metrics by system
summary_std.csv               # standard deviations by system
bootstrap_ci.csv              # descriptive bootstrap intervals
scheduler_diagnostics.csv     # held-out calibration and risk diagnostics
paired_changes.csv            # corrected and introduced errors
thresholds.csv                # FP32/INT8 thresholds and calibration FAR
tradeoffs.png                 # accuracy/escalation tradeoff plot
meta.json                     # dataset, protocol, costs, and provenance
```

The most important values to report are usually INT8 accuracy relative to
FP32, scheduler accuracy at fixed escalation budgets, TAR and FAR, agreement
with FP32, corrected versus introduced errors, confidence intervals, and
measured or carefully qualified speedup.

## Full-run result figures

The following figures summarize the current full LFW and XQLFW runs. The
horizontal axis is the fraction of verification pairs escalated from INT8 to
FP32. The vertical axis is accuracy or agreement with the FP32 reference.

The important pattern is that INT8 is the zero-escalation baseline, FP32 is the
100%-escalation reference, and the learned/margin policies trace the accuracy
recovered as more difficult pairs are rechecked.

### Accuracy versus FP32 escalation

![Full-run accuracy versus FP32 escalation](figures/full_run_accuracy_escalation.png)

### Agreement with FP32 versus escalation

![Full-run agreement with FP32 versus escalation](figures/full_run_agreement_escalation.png)

These figures are descriptive summaries of the current full-run tables. The
confidence intervals in each run's `bootstrap_ci.csv` should be used when
deciding whether small differences between policies are statistically
meaningful.

## How to interpret the experiment

The FP32 row has an escalation rate of 100% because it is the all-FP32
reference. The INT8-only row has an escalation rate of 0% because it never
uses FP32. These values describe computation, not accuracy.

The research result is the tradeoff curve: how much accuracy and FP32
agreement can be recovered for a given percentage of escalated pairs.

The learned scheduler should be compared against the margin, random, and
quality-only controls. A useful scheduler should improve over INT8 and random
escalation at the same approximate compute budget, while avoiding a large
increase in introduced errors.

## Current limitations and claims

The current package does not provide:

- a formal theorem guaranteeing future-data risk control;
- a certified adversarial or spoof detector;
- Jetson/TensorRT measurements;
- energy-per-verification measurements;
- quantization-aware fine-tuning;
- a guarantee of generalization beyond the evaluated datasets;

## Data and model licensing

The model weights, LFW binary, CFP-FF calibration binary, and XQLFW data have
their own licenses and distribution terms. Obtain them from authorized sources
and check their terms before redistribution. This repository is intended to
contain experiment code, documentation, and the notebook—not restricted model
or dataset binaries.
