# Running `biometric_security_updated.ipynb`

This is the recommended Colab workflow for the current hybrid LFW/XQLFW
experiment.

## 1. Put the input files in Google Drive

Create:

```text
My Drive/CS228/
```

Upload:

```text
w600k_r50.onnx
lfw.bin
cfp_ff.bin
```

`cfp_ff.bin` is the separate INT8 calibration set. It is not an evaluation
file and should not be replaced with `lfw.bin`.

## 2. Open the notebook

Open `biometric_security_updated.ipynb` in Google Colab. The notebook will:

- install Python dependencies;
- mount Google Drive;
- create `/content/hybrid_project`;
- write the current experiment scripts into that temporary workspace;
- run the LFW and XQLFW commands;
- save results back to Drive.

## 3. Smoke test

In the configuration cell set:

```python
RUN_MODE = 'smoke'
```

Run the cells in order. The smoke run checks model paths, separate calibration,
INT8 quantization, scoring, scheduler fitting, result export, and XQLFW
download/evaluation using small subsets.

## 4. Full evaluation

After the smoke run completes successfully, change only:

```python
RUN_MODE = 'full'
```

Rerun the configuration cell, the LFW evaluation cell, the XQLFW evaluation
cell, and the analysis cell. You do not need to rerun the script-writing cells
unless the notebook code itself has changed.

If the Colab runtime was restarted, run the notebook from the beginning.

The full CPU run can take hours. Do not delete the Drive output folders while
the run is in progress.

## 5. Output locations

The notebook writes:

```text
My Drive/CS228/results_hybrid_lfw/
My Drive/CS228/results_hybrid_xqlfw/
```

Each directory should contain:

```text
all_splits.csv
bootstrap_ci.csv
meta.json
paired_changes.csv
scheduler_diagnostics.csv
scores.npz
summary_mean.csv
summary_std.csv
thresholds.csv
tradeoffs.png
```

The LFW output also contains the frozen INT8 model used by the XQLFW run:

```text
results_hybrid_lfw/w600k_r50_int8.onnx
```

## 6. Inspect XQLFW results

After the XQLFW cell completes, add a new code cell and run:

```python
from pathlib import Path
import pandas as pd

xqlfw_dir = Path('/content/drive/MyDrive/CS228/results_hybrid_xqlfw')

print('Folder exists:', xqlfw_dir.exists())
for file in sorted(xqlfw_dir.iterdir()):
    print(file.name, f'{file.stat().st_size / 1e6:.2f} MB')

summary = pd.read_csv(xqlfw_dir / 'summary_mean.csv')
display(summary[[
    'system', 'accuracy', 'TAR', 'FAR',
    'agreement_FP32', 'escalation', 'accuracy_gain_pp'
]])

diagnostics = pd.read_csv(xqlfw_dir / 'scheduler_diagnostics.csv')
display(diagnostics)
```

## 7. Important interpretation notes

- FP32 reference escalation is 100% because every pair uses FP32.
- INT8-only escalation is 0% because no pair is rechecked with FP32.
- Escalation is a computation metric, not an accuracy metric.
- The learned scheduler is trained only on fold calibration data.
- The test fold is not used to train the scheduler or choose its cutoff.
- `risk_target_met` is an empirical held-out check, not a formal future-data
  guarantee.

## 8. Reproducibility checklist

Record the following for any report or paper:

- notebook version or Git commit;
- model filename and checksum if available;
- LFW and XQLFW pair counts;
- separate calibration file used;
- FAR target;
- false-accept and false-reject costs;
- escalation budgets;
- Colab runtime type and ONNX Runtime version;
- output `meta.json` and `bootstrap_ci.csv`.
