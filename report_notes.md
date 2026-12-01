# Report Notes: Quantization Strategy

## Post-training INT8 quantization versus INT8 training

This project uses post-training static INT8 quantization of a pretrained FP32 ArcFace-R50 model. The FP32 model remains the reference system, while the INT8 model is evaluated as a smaller and faster approximation of that same model.

This is preferable for the current project because the research question is whether adaptive-precision verification can preserve FP32 decisions while reducing computation. Comparing two versions of the same pretrained model isolates the effect of quantization and allows the two-tier system to measure how often FP32 correction is needed.

Training an INT8 model from scratch would not necessarily be better. It would require substantial face-recognition training data, additional compute, careful loss and sampling design, and an INT8-compatible training pipeline. It would also make it harder to determine whether performance differences came from quantization or from the separate training process.

Quantization-aware fine-tuning could potentially improve INT8 accuracy by allowing the model to adapt to simulated quantization errors during training. However, it requires training data and additional compute, so it is outside the current scope.

### Current project choice

- Post-training static INT8 quantization is the baseline.
- FP32 and INT8 remain directly comparable because they originate from the same pretrained model.
- The two-tier system measures how often FP32 correction is needed for borderline cases.
- The results directly support the adaptive-precision research question.

### Future work

Quantization-aware fine-tuning could be investigated in a later phase to determine whether INT8 accuracy can be improved while retaining the latency and memory benefits of quantization.

### Current hybrid extension

The updated implementation extends the original margin-only experiment with a
calibrated INT8-to-FP32 scheduler. The face-recognition model remains frozen;
only a lightweight logistic-regression gate is fit on fold calibration data to
predict INT8/FP32 decision disagreement. The evaluation includes LFW and the
official XQLFW protocol, separate CFP-FF activation calibration, random and
quality-only controls, asymmetric false-accept/false-reject costs, budgeted
escalation, empirical risk diagnostics, bootstrap intervals, and paired error
counts.
