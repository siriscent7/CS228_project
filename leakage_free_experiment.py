#!/usr/bin/env python3
"""Leakage-free adaptive-precision face-verification experiment.

This script implements the current Phase One project from start to finish:

1. Load aligned LFW verification pairs from ``lfw.bin``.
2. Reserve an image-disjoint calibration set for INT8 activation calibration.
3. Quantize the pretrained FP32 ArcFace-R50 ONNX model.
4. Score LFW pairs with FP32 and INT8 models.
5. Evaluate FP32-only, INT8-only, margin-gated two-tier, and random escalation.
6. Save models, metrics, cached scores, metadata, and a plot.

The important leakage fix is that the 100 images used to calibrate INT8
activation ranges are selected before evaluation and are removed, together
with every pair sharing one of those images, from all evaluation splits.

Example:

    python leakage_free_experiment.py \
        --fp32-model /path/to/w600k_r50.onnx \
        --lfw-bin /path/to/lfw.bin \
        --output-dir ./results

For a quick smoke test, use ``--n-pairs 600``. The default runs all available
LFW pairs and can take a long time on a CPU.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import pickle
import platform
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score


FAR_TARGET = 0.01
N_SPLITS = 10
N_QUANT_CALIB_PAIRS = 50  # 25 positive + 25 negative = 100 images
SEED = 0
BUDGETS = (0.005, 0.01, 0.02, 0.05, 0.10, 0.20)
DEFAULT_FA_COST = 1.0 / FAR_TARGET
DEFAULT_FR_COST = 1.0
DEFAULT_RISK_ALPHA = 0.01


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fp32-model", type=Path, required=True)
    parser.add_argument("--lfw-bin", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--n-pairs", type=int, default=None,
                        help="Balanced smoke-test subset, e.g. 600; default is all pairs")
    parser.add_argument("--threads", type=int, default=0,
                        help="ONNX Runtime intra-op threads; 0 means runtime default")
    parser.add_argument("--force-requantize", action="store_true")
    parser.add_argument("--skip-benchmark", action="store_true")
    parser.add_argument("--fa-cost", type=float, default=DEFAULT_FA_COST,
                        help="Cost assigned to an INT8 accept that FP32 rejects")
    parser.add_argument("--fr-cost", type=float, default=DEFAULT_FR_COST,
                        help="Cost assigned to an INT8 reject that FP32 accepts")
    parser.add_argument("--risk-alpha", type=float, default=DEFAULT_RISK_ALPHA,
                        help="Normalized residual-risk target for the risk policy")
    return parser.parse_args()


def load_lfw_bin(path: Path, n_pairs: int | None = None,
                 seed: int = SEED) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load aligned LFW image pairs and labels from InsightFace's lfw.bin."""
    with path.open("rb") as handle:
        bins, issame = pickle.load(handle, encoding="bytes")

    labels = np.asarray(issame, dtype=int)
    if n_pairs is not None:
        if n_pairs % 2:
            raise ValueError("--n-pairs must be even")
        rng = np.random.RandomState(seed)
        selected = np.concatenate([
            rng.choice(np.where(labels == cls)[0], n_pairs // 2, replace=False)
            for cls in (0, 1)
        ])
        selected = np.sort(selected)
        bins = [bins[2 * i + j] for i in selected for j in (0, 1)]
        labels = labels[selected]

    images = [np.asarray(Image.open(io.BytesIO(raw)).convert("RGB")) for raw in bins]
    img_a = np.stack(images[0::2])
    img_b = np.stack(images[1::2])
    if img_a.shape[1:] != (112, 112, 3):
        raise ValueError(f"Expected RGB 112x112 images, got {img_a.shape}")
    return img_a, img_b, labels


def load_calibration_images(path: Path, n_images: int = 100,
                            seed: int = SEED) -> np.ndarray:
    """Load image-only INT8 calibration data from a separate InsightFace .bin.

    The calibration file may be CFP-FF/CFP-FP/AgeDB from the MS1M archive.
    It must be separate from every evaluation benchmark used for reporting.
    """
    with path.open("rb") as handle:
        bins, _ = pickle.load(handle, encoding="bytes")
    if len(bins) < n_images:
        raise ValueError(f"Calibration file has only {len(bins)} images; need {n_images}")
    rng = np.random.RandomState(seed)
    selected = rng.choice(len(bins), n_images, replace=False)
    images = [np.asarray(Image.open(io.BytesIO(bins[int(i)])).convert("RGB"))
              for i in selected]
    result = np.stack(images)
    if result.shape[1:] != (112, 112, 3):
        raise ValueError(f"Expected RGB 112x112 calibration images, got {result.shape}")
    return result


def image_key(image: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()


def make_leakage_free_plan(
    img_a: np.ndarray,
    img_b: np.ndarray,
    labels: np.ndarray,
    n_calib_pairs: int = N_QUANT_CALIB_PAIRS,
    n_splits: int = N_SPLITS,
    seed: int = SEED,
) -> dict:
    """Create an image-disjoint INT8 calibration set and evaluation splits.

    The reserved calibration pairs are never evaluated. Additionally, every
    pair sharing a reserved calibration image is removed from evaluation. This
    is stricter than merely removing the selected pair indices.
    """
    labels = np.asarray(labels, dtype=int)
    if len(labels) != len(img_a) or len(labels) != len(img_b):
        raise ValueError("Image arrays and labels must have equal lengths")
    if n_calib_pairs % 2:
        raise ValueError("n_calib_pairs must be even")

    pair_keys = [(image_key(img_a[i]), image_key(img_b[i])) for i in range(len(labels))]
    rng = np.random.RandomState(seed)
    selected: list[int] = []
    used_images: set[str] = set()
    per_class = n_calib_pairs // 2

    for cls in (0, 1):
        candidates = rng.permutation(np.where(labels == cls)[0])
        for pair_index in candidates:
            pair_index = int(pair_index)
            keys = set(pair_keys[pair_index])
            if keys & used_images:
                continue
            selected.append(pair_index)
            used_images.update(keys)
            if sum(labels[i] == cls for i in selected) == per_class:
                break
        if sum(labels[i] == cls for i in selected) != per_class:
            raise RuntimeError("Could not construct an image-disjoint calibration set")

    quant_calibration_pair_indices = np.array(sorted(selected), dtype=int)
    quant_calibration_images = np.concatenate([
        img_a[quant_calibration_pair_indices],
        img_b[quant_calibration_pair_indices],
    ], axis=0)

    evaluation_pair_indices = np.array([
        i for i, keys in enumerate(pair_keys)
        if not (set(keys) & used_images)
    ], dtype=int)

    # These indices refer to the original arrays. This lets the experiment
    # score once and then apply each split without accidental reindexing.
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for _ in range(n_splits):
        split_calibration: list[np.ndarray] = []
        split_test: list[np.ndarray] = []
        for cls in (0, 1):
            class_indices = evaluation_pair_indices[labels[evaluation_pair_indices] == cls]
            class_indices = rng.permutation(class_indices)
            midpoint = len(class_indices) // 2
            split_calibration.append(class_indices[:midpoint])
            split_test.append(class_indices[midpoint:])
        splits.append((
            np.sort(np.concatenate(split_calibration)),
            np.sort(np.concatenate(split_test)),
        ))

    return {
        "quant_calibration_images": quant_calibration_images,
        "quant_calibration_pair_indices": quant_calibration_pair_indices,
        "evaluation_pair_indices": evaluation_pair_indices,
        "splits": splits,
    }


class OrtEmbedder:
    def __init__(self, model_path: Path, threads: int = 0):
        import onnxruntime as ort

        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            str(model_path), options, providers=["CPUExecutionProvider"]
        )
        input_info = self.session.get_inputs()[0]
        self.input_name = input_info.name
        self.fixed_batch = input_info.shape[0] if isinstance(input_info.shape[0], int) else None

    @staticmethod
    def prepare(images: np.ndarray) -> np.ndarray:
        values = (images.astype(np.float32) - 127.5) / 127.5
        return np.ascontiguousarray(values.transpose(0, 3, 1, 2))

    def embed(self, images: np.ndarray, batch_size: int = 32) -> np.ndarray:
        batch_size = self.fixed_batch or batch_size
        outputs = []
        for start in range(0, len(images), batch_size):
            chunk = images[start:start + batch_size]
            count = len(chunk)
            if self.fixed_batch and count < batch_size:
                chunk = np.concatenate([
                    chunk,
                    np.repeat(chunk[-1:], batch_size - count, axis=0),
                ])
            result = self.session.run(None, {self.input_name: self.prepare(chunk)})[0]
            outputs.append(result[:count])
        embeddings = np.concatenate(outputs)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        return embeddings / np.maximum(norms, 1e-12)


class CalibrationReader:
    def __init__(self, images: np.ndarray, input_name: str, batch_size: int):
        self.batches = iter([
            {input_name: OrtEmbedder.prepare(images[start:start + batch_size])}
            for start in range(0, len(images), batch_size)
            if len(images[start:start + batch_size]) == batch_size
        ])

    def get_next(self):
        return next(self.batches, None)


def quantize_model(
    fp32_path: Path,
    int8_path: Path,
    calibration_images: np.ndarray,
    report_path: Path,
    threads: int = 0,
    force: bool = False,
) -> None:
    """Create a post-training static INT8 ONNX model from FP32."""
    import onnx
    import onnxruntime as ort
    from onnx import version_converter
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    del CalibrationDataReader  # kept in the import list for documentation

    if int8_path.exists() and report_path.exists() and not force:
        try:
            ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
            print(f"Reusing existing INT8 model: {int8_path}")
            return
        except Exception:
            print("Existing INT8 model could not be loaded; rebuilding it")

    int8_path.parent.mkdir(parents=True, exist_ok=True)
    opset13_path = int8_path.with_name(int8_path.stem + "_opset13.onnx")
    if not opset13_path.exists() or force:
        source = onnx.load(str(fp32_path))
        converted = version_converter.convert_version(source, 13)
        onnx.save(converted, str(opset13_path))

    reference = OrtEmbedder(fp32_path, threads)
    input_name = reference.input_name
    batch_size = reference.fixed_batch or 1
    reader = CalibrationReader(calibration_images, input_name, batch_size)

    t0 = time.perf_counter()
    quantize_static(
        str(opset13_path),
        str(int8_path),
        reader,
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        reduce_range=False,
        weight_type=QuantType.QUInt8,
        activation_type=QuantType.QUInt8,
        op_types_to_quantize=["Conv", "MatMul", "Gemm"],
        calibrate_method=CalibrationMethod.MinMax,
    )
    elapsed = time.perf_counter() - t0
    size_mb = int8_path.stat().st_size / 1e6
    report = {
        "method": "post_training_static_quantization",
        "variant": "w_u8_a_u8",
        "calibration_images": int(len(calibration_images)),
        "calibration_pairs": int(len(calibration_images) // 2),
        "size_mb": size_mb,
        "quantization_seconds": elapsed,
    }
    report_path.write_text(json.dumps(report, indent=2))
    print(f"Created INT8 model: {int8_path} ({size_mb:.1f} MB)")


def pair_scores(model: OrtEmbedder, img_a: np.ndarray, img_b: np.ndarray) -> np.ndarray:
    return np.sum(model.embed(img_a) * model.embed(img_b), axis=1)


def threshold_at_far(negative_scores: np.ndarray, far: float) -> float:
    negatives = np.sort(np.asarray(negative_scores, dtype=np.float64))
    if not len(negatives) or not 0 <= far < 1 or not np.isfinite(negatives).all():
        raise ValueError("Need finite impostor scores and 0 <= FAR < 1")
    allowed = int(np.floor(far * len(negatives)))
    index = len(negatives) - allowed - 1
    # Move above the boundary so ties cannot push empirical FAR above target.
    return float(np.nextafter(negatives[index], np.inf))


def margin_for_budget(scores: np.ndarray, threshold: float, budget: float) -> float:
    if budget <= 0:
        return 0.0
    return float(np.quantile(np.abs(np.asarray(scores) - threshold), budget))


def two_tier(s8, s32, tau8, tau32, delta):
    escalate = np.abs(s8 - tau8) < delta
    decisions = np.where(escalate, s32 >= tau32, s8 >= tau8)
    return decisions, escalate


def pair_quality_features(img_a: np.ndarray, img_b: np.ndarray) -> np.ndarray:
    """Compute cheap, model-independent pair features for the scheduler.

    These features are available before an FP32 re-check. They deliberately
    avoid face identities, labels, and FP32 outputs. The feature set captures
    coarse brightness, contrast, sharpness, saturation, and pair consistency.
    """
    def one_image(images: np.ndarray) -> np.ndarray:
        values = images.astype(np.float32) / 255.0
        gray = (0.299 * values[..., 0] +
                0.587 * values[..., 1] +
                0.114 * values[..., 2])
        brightness = gray.mean(axis=(1, 2))
        contrast = gray.std(axis=(1, 2))
        sharpness = (
            np.abs(np.diff(gray, axis=1)).mean(axis=(1, 2)) +
            np.abs(np.diff(gray, axis=2)).mean(axis=(1, 2))
        )
        saturation = ((values <= 0.02) | (values >= 0.98)).mean(axis=(1, 2, 3))
        return np.column_stack([brightness, contrast, sharpness, saturation])

    quality_a = one_image(img_a)
    quality_b = one_image(img_b)
    return np.column_stack([
        quality_a,
        quality_b,
        np.abs(quality_a - quality_b),
        np.abs(img_a.astype(np.float32) - img_b.astype(np.float32)).mean(
            axis=(1, 2, 3)
        ) / 255.0,
    ])


def scheduler_features(static_features: np.ndarray, scores: np.ndarray,
                       threshold: float) -> np.ndarray:
    """Build features available after the INT8 score is known."""
    scores = np.asarray(scores, dtype=float)
    q_decision = (scores >= threshold).astype(float)
    return np.column_stack([
        static_features,
        scores,
        np.abs(scores - threshold),
        q_decision,
    ])


class ConstantProbability:
    """Fallback probability estimator for a one-class training subset."""
    def __init__(self, probability: float):
        self.probability = float(np.clip(probability, 0.0, 1.0))

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        p = np.full(len(features), self.probability, dtype=float)
        return np.column_stack([1.0 - p, p])


def fit_probability_model(features: np.ndarray, targets: np.ndarray,
                          seed: int = SEED):
    """Fit a lightweight probability model, with a safe constant fallback."""
    targets = np.asarray(targets, dtype=int)
    if len(targets) == 0:
        return ConstantProbability(0.0)
    if np.unique(targets).size < 2:
        return ConstantProbability(float(targets.mean()))

    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression(max_iter=500, random_state=seed)
    model.fit(features, targets)
    return model


def positive_probability(model, features: np.ndarray) -> np.ndarray:
    return np.asarray(model.predict_proba(features)[:, 1], dtype=float)


def split_scheduler_calibration(indices: np.ndarray,
                                seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Split a threshold-calibration fold into estimator and policy folds."""
    indices = np.asarray(indices, dtype=int)
    if len(indices) < 4:
        raise ValueError("Need at least four calibration pairs for scheduler fitting")
    rng = np.random.RandomState(seed)
    shuffled = rng.permutation(indices)
    cut = min(max(2, int(round(0.6 * len(shuffled)))), len(shuffled) - 2)
    return np.sort(shuffled[:cut]), np.sort(shuffled[cut:])


def fit_disagreement_estimators(features: np.ndarray, s8: np.ndarray,
                                s32: np.ndarray, threshold8: float,
                                threshold32: float, fit_indices: np.ndarray,
                                seed: int = SEED) -> dict:
    """Fit symmetric and directional INT8/FP32 disagreement estimators."""
    q = np.asarray(s8[fit_indices] >= threshold8, dtype=int)
    f = np.asarray(s32[fit_indices] >= threshold32, dtype=int)
    x = features[fit_indices]

    symmetric = fit_probability_model(x, (q != f).astype(int), seed)
    fa_mask = q == 1
    fr_mask = q == 0
    fa_model = fit_probability_model(x[fa_mask], (f[fa_mask] == 0).astype(int), seed)
    fr_model = fit_probability_model(x[fr_mask], (f[fr_mask] == 1).astype(int), seed)
    return {"symmetric": symmetric, "fa": fa_model, "fr": fr_model}


def directional_risk(models: dict, features: np.ndarray, int8_scores: np.ndarray,
                     threshold8: float, fa_cost: float, fr_cost: float) -> np.ndarray:
    """Predict normalized asymmetric cost of not escalating this pair."""
    q = np.asarray(int8_scores >= threshold8, dtype=int)
    p_fa = positive_probability(models["fa"], features)
    p_fr = positive_probability(models["fr"], features)
    max_cost = max(float(fa_cost), float(fr_cost), 1e-12)
    raw = np.where(q == 1, fa_cost * p_fa, fr_cost * p_fr)
    return raw / max_cost


def realized_directional_loss(int8_scores: np.ndarray, fp32_scores: np.ndarray,
                              threshold8: float, threshold32: float,
                              fa_cost: float, fr_cost: float) -> np.ndarray:
    """Return normalized realized INT8/FP32 disagreement cost."""
    q = np.asarray(int8_scores >= threshold8, dtype=int)
    f = np.asarray(fp32_scores >= threshold32, dtype=int)
    max_cost = max(float(fa_cost), float(fr_cost), 1e-12)
    raw = np.where(
        (q == 1) & (f == 0), fa_cost,
        np.where((q == 0) & (f == 1), fr_cost, 0.0),
    )
    return raw / max_cost


def budget_threshold(calibration_scores: np.ndarray, budget: float) -> float:
    """Choose a score threshold targeting a maximum calibration escalation rate."""
    scores = np.asarray(calibration_scores, dtype=float)
    if budget <= 0:
        return float("inf")
    if budget >= 1:
        return float("-inf")
    return float(np.quantile(scores, 1.0 - budget))


def conformal_risk_threshold(predicted_risk: np.ndarray,
                            realized_loss: np.ndarray,
                            alpha: float) -> float:
    """Select the least-escalating threshold meeting a finite-sample risk bound.

    The loss is normalized to [0, 1]. A pair with predicted risk at or above
    the selected threshold is escalated and therefore contributes zero
    residual disagreement loss.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("risk alpha must be between 0 and 1")
    predicted_risk = np.asarray(predicted_risk, dtype=float)
    realized_loss = np.asarray(realized_loss, dtype=float)
    if len(predicted_risk) == 0:
        return float("inf")

    candidates = np.unique(np.concatenate([
        predicted_risk,
        [np.nextafter(float(np.max(predicted_risk)), float("inf"))],
    ]))
    n = len(realized_loss)
    best = None
    for threshold in candidates:
        # Escalated examples have zero residual loss, but remain in the
        # denominator of the empirical risk estimate.
        residual = np.where(predicted_risk < threshold, realized_loss, 0.0)
        upper_bound = (n / (n + 1.0)) * float(residual.mean())
        upper_bound += 1.0 / (n + 1.0)
        if upper_bound <= alpha:
            best = float(threshold)
    if best is None:
        best = float(np.min(predicted_risk))
    return best


def benchmark_pair_cost(model: OrtEmbedder, images: np.ndarray, reps: int = 3) -> float:
    sample = images[:1]
    for _ in range(1):
        model.embed(sample, batch_size=1)
    timings = []
    for _ in range(reps):
        start = time.perf_counter()
        model.embed(sample, batch_size=1)
        timings.append(time.perf_counter() - start)
    return float(np.median(timings) * 2 * 1000)


def evaluate_split(s8, s32, labels, calibration_indices, test_indices, c1, c2,
                   static_features, fa_cost=DEFAULT_FA_COST,
                   fr_cost=DEFAULT_FR_COST, risk_alpha=DEFAULT_RISK_ALPHA,
                   scheduler_seed=SEED):
    y_cal = labels[calibration_indices]
    tau8 = threshold_at_far(s8[calibration_indices][y_cal == 0], FAR_TARGET)
    tau32 = threshold_at_far(s32[calibration_indices][y_cal == 0], FAR_TARGET)
    y_test = labels[test_indices]
    reference = s32[test_indices] >= tau32
    int8_reference = s8[test_indices] >= tau8
    rows = []

    def add(name, decisions, escalated):
        positive = y_test == 1
        negative = y_test == 0
        rows.append({
            "system": name,
            "TAR": float(decisions[positive].mean()),
            "FAR": float(decisions[negative].mean()),
            "accuracy": float(np.mean(decisions == (y_test == 1))),
            "agreement_FP32": float(np.mean(decisions == reference)),
            "escalation": float(np.mean(escalated)),
            "estimated_latency_ms": float(c1 + np.mean(escalated) * c2),
            "estimated_speedup": float(c2 / (c1 + np.mean(escalated) * c2))
            if np.isfinite(c1) and np.isfinite(c2) else float("nan"),
        })
        corrected = np.sum((int8_reference != (y_test == 1)) &
                           (decisions == (y_test == 1)))
        introduced = np.sum((int8_reference == (y_test == 1)) &
                            (decisions != (y_test == 1)))
        rows[-1]["corrected_vs_INT8"] = int(corrected)
        rows[-1]["introduced_vs_INT8"] = int(introduced)
        rows[-1]["accuracy_gain_pp"] = float(
            100.0 * (corrected - introduced) / len(y_test)
        )

    add("FP32 (reference)", reference, np.ones(len(reference), dtype=bool))
    rows[-1]["estimated_latency_ms"] = c2
    add("INT8 only", s8[test_indices] >= tau8, np.zeros(len(reference), dtype=bool))

    # Keep estimator fitting and policy calibration separate. The estimator
    # learns which INT8 cases disagree with FP32; the policy fold chooses the
    # operating threshold without using test pairs.
    estimator_indices, policy_indices = split_scheduler_calibration(
        calibration_indices, scheduler_seed
    )
    features = scheduler_features(static_features, s8, tau8)
    models = fit_disagreement_estimators(
        features, s8, s32, tau8, tau32, estimator_indices, scheduler_seed
    )
    quality_model = fit_probability_model(
        static_features[estimator_indices],
        ((s8[estimator_indices] >= tau8) !=
         (s32[estimator_indices] >= tau32)).astype(int),
        scheduler_seed,
    )
    p_disagreement = positive_probability(models["symmetric"], features)
    p_quality_disagreement = positive_probability(
        quality_model, static_features
    )
    predicted_risk = directional_risk(
        models, features, s8, tau8, fa_cost, fr_cost
    )
    policy_risk_loss = realized_directional_loss(
        s8[policy_indices], s32[policy_indices], tau8, tau32,
        fa_cost, fr_cost
    )

    for budget in BUDGETS:
        learned_cutoff = budget_threshold(p_disagreement[policy_indices], budget)
        # Strict comparison is intentional: when the calibration fold sees no
        # disagreement, the predicted risk is exactly zero and the scheduler
        # must not escalate every pair merely because the budget cutoff is 0.
        learned_escalated = p_disagreement[test_indices] > learned_cutoff
        learned_decisions = np.where(
            learned_escalated,
            s32[test_indices] >= tau32,
            s8[test_indices] >= tau8,
        )
        add(f"Learned disagreement b={budget:g}",
            learned_decisions, learned_escalated)

        quality_cutoff = budget_threshold(
            p_quality_disagreement[policy_indices], budget
        )
        quality_escalated = p_quality_disagreement[test_indices] > quality_cutoff
        quality_decisions = np.where(
            quality_escalated,
            s32[test_indices] >= tau32,
            s8[test_indices] >= tau8,
        )
        add(f"Quality-only b={budget:g}",
            quality_decisions, quality_escalated)

        risk_cutoff = budget_threshold(predicted_risk[policy_indices], budget)
        risk_escalated = predicted_risk[test_indices] > risk_cutoff
        risk_decisions = np.where(
            risk_escalated,
            s32[test_indices] >= tau32,
            s8[test_indices] >= tau8,
        )
        add(f"Risk-controlled budget b={budget:g}",
            risk_decisions, risk_escalated)

    risk_cutoff = conformal_risk_threshold(
        predicted_risk[policy_indices], policy_risk_loss, risk_alpha
    )
    risk_escalated = predicted_risk[test_indices] >= risk_cutoff
    risk_decisions = np.where(
        risk_escalated,
        s32[test_indices] >= tau32,
        s8[test_indices] >= tau8,
    )
    add(f"Risk-controlled alpha={risk_alpha:g}",
        risk_decisions, risk_escalated)

    for budget in BUDGETS:
        delta = margin_for_budget(s8[calibration_indices], tau8, budget)
        decisions, escalated = two_tier(
            s8[test_indices], s32[test_indices], tau8, tau32, delta
        )
        add(f"Two-tier (margin) b={budget:g}", decisions, escalated)

        random = np.random.RandomState(int(budget * 100000) + len(test_indices))
        random_escalated = np.zeros(len(test_indices), dtype=bool)
        n_random = int(escalated.sum())
        if n_random:
            random_escalated[random.choice(len(test_indices), n_random, replace=False)] = True
        random_decisions = np.where(
            random_escalated,
            s32[test_indices] >= tau32,
            s8[test_indices] >= tau8,
        )
        add(f"Random escalation b={budget:g}", random_decisions, random_escalated)

    return rows


def save_plot(rows, output_path: Path) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd

    frame = pd.DataFrame(rows)
    margin = frame[frame.system.str.startswith("Two-tier (margin)")]
    random = frame[frame.system.str.startswith("Random escalation")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(margin.escalation, margin.agreement_FP32, "o-", label="Margin gate")
    axes[0].plot(random.escalation, random.agreement_FP32, "s--", label="Random")
    axes[0].set(xlabel="Escalation rate", ylabel="Agreement with FP32")
    axes[0].legend()
    axes[1].plot(margin.escalation, margin.accuracy, "o-", label="Two-tier")
    axes[1].set(xlabel="Escalation rate", ylabel="Accuracy")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    int8_path = output / "w600k_r50_int8.onnx"

    img_a, img_b, labels = load_lfw_bin(args.lfw_bin, args.n_pairs)
    plan = make_leakage_free_plan(img_a, img_b, labels)
    calibration_images = plan["quant_calibration_images"]
    splits = plan["splits"]
    evaluation_indices = plan["evaluation_pair_indices"]

    print(f"Loaded {len(labels)} LFW pairs")
    print(f"INT8 calibration images: {len(calibration_images)}")
    print(f"Evaluation pairs after image-disjoint holdout: {len(evaluation_indices)}")

    quantize_model(
        args.fp32_model,
        int8_path,
        calibration_images,
        output / "quant_report.json",
        threads=args.threads,
        force=args.force_requantize,
    )

    fp32 = OrtEmbedder(args.fp32_model, args.threads)
    int8 = OrtEmbedder(int8_path, args.threads)
    eval_a = img_a[evaluation_indices]
    eval_b = img_b[evaluation_indices]
    eval_labels = labels[evaluation_indices]
    static_features = pair_quality_features(eval_a, eval_b)

    scores_path = output / "embeddings.npz"
    if scores_path.exists() and not args.force_requantize:
        cached = np.load(scores_path)
        s32 = cached["s_fp32"]
        s8 = cached["s_int8"]
        if not np.array_equal(cached["labels"], eval_labels):
            s32 = pair_scores(fp32, eval_a, eval_b)
            s8 = pair_scores(int8, eval_a, eval_b)
    else:
        s32 = pair_scores(fp32, eval_a, eval_b)
        s8 = pair_scores(int8, eval_a, eval_b)
    np.savez(scores_path, s_fp32=s32, s_int8=s8, labels=eval_labels)

    # Convert global pair indices to local evaluation-array indices.
    local_position = {int(global_i): local_i for local_i, global_i in enumerate(evaluation_indices)}
    rows = []
    c1 = c2 = float("nan")
    if not args.skip_benchmark:
        c1 = benchmark_pair_cost(int8, eval_a)
        c2 = benchmark_pair_cost(fp32, eval_a)
        print(f"Estimated INT8 pair cost: {c1:.2f} ms")
        print(f"Estimated FP32 pair cost: {c2:.2f} ms")

    for split_number, (global_cal, global_test) in enumerate(splits):
        cal = np.array([local_position[int(i)] for i in global_cal], dtype=int)
        test = np.array([local_position[int(i)] for i in global_test], dtype=int)
        for row in evaluate_split(
            s8, s32, eval_labels, cal, test, c1, c2, static_features,
            fa_cost=args.fa_cost, fr_cost=args.fr_cost,
            risk_alpha=args.risk_alpha, scheduler_seed=SEED + split_number,
        ):
            row["split"] = split_number
            rows.append(row)

    import pandas as pd
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "all_splits.csv", index=False)
    frame.groupby("system").mean(numeric_only=True).to_csv(output / "summary_mean.csv")
    frame.groupby("system").std(numeric_only=True).to_csv(output / "summary_std.csv")
    save_plot(rows, output / "agreement_vs_escalation.png")

    metadata = {
        "n_input_pairs": int(len(labels)),
        "n_evaluation_pairs": int(len(eval_labels)),
        "n_quant_calibration_images": int(len(calibration_images)),
        "n_splits": N_SPLITS,
        "far_target": FAR_TARGET,
        "auc_fp32": float(roc_auc_score(eval_labels, s32)),
        "auc_int8": float(roc_auc_score(eval_labels, s8)),
        "int8_mb": int8_path.stat().st_size / 1e6,
        "fp32_mb": args.fp32_model.stat().st_size / 1e6,
        "int8_pair_ms": c1,
        "fp32_pair_ms": c2,
        "fa_cost": args.fa_cost,
        "fr_cost": args.fr_cost,
        "risk_alpha": args.risk_alpha,
        "scheduler": "directional_disagreement_with_budget_and_conformal_risk_modes",
        "cpu": platform.processor(),
        "python": platform.python_version(),
        "leakage_fix": "image-disjoint quantization calibration holdout",
    }
    (output / "meta.json").write_text(json.dumps(metadata, indent=2))
    print(f"Saved results to {output.resolve()}")


if __name__ == "__main__":
    main()
