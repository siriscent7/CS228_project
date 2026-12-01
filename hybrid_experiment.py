#!/usr/bin/env python3
"""Hybrid LFW/XQLFW evaluation for adaptive-precision face verification.

This runner combines the official XQLFW evaluation harness with the
leakage-aware INT8/FP32 schedulers implemented in leakage_free_experiment.py.
It preserves the existing fixed-margin and random controls and adds paired
error metrics: corrections, introduced errors, net accuracy gain, and speedup.

For LFW, INT8 quantization is calibrated with the image-disjoint holdout used
by the original experiment. For XQLFW, pass a prebuilt frozen INT8 model with
--int8-model; the model's calibration provenance is recorded in meta.json.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import pickle
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

import leakage_free_experiment as core


XQLFW_BASE_URL = "https://github.com/Martlgap/xqlfw/releases/download/1.0/"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("lfw", "xqlfw"), default="lfw")
    parser.add_argument("--protocol", choices=("official_10fold", "random_50_50"),
                        default="official_10fold")
    parser.add_argument("--fp32-model", type=Path, required=True)
    parser.add_argument("--int8-model", type=Path, default=None,
                        help="Existing INT8 model; required for XQLFW")
    parser.add_argument("--lfw-bin", type=Path, default=None)
    parser.add_argument("--quant-calibration-bin", type=Path, default=None,
                        help="Separate InsightFace .bin used only for INT8 calibration")
    parser.add_argument("--xqlfw-zip", type=Path, default=None)
    parser.add_argument("--xqlfw-pairs", type=Path, default=None)
    parser.add_argument("--download-xqlfw-dir", type=Path, default=None,
                        help="Download official XQLFW files into this directory")
    parser.add_argument("--output-dir", type=Path, default=Path("results-hybrid"))
    parser.add_argument("--n-pairs", type=int, default=None,
                        help="LFW random smoke subset; omit for all LFW pairs")
    parser.add_argument("--smoke-pairs-per-class-per-fold", type=int, default=None,
                        help="XQLFW smoke size per class in each official fold")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--force-requantize", action="store_true")
    parser.add_argument("--skip-benchmark", action="store_true")
    parser.add_argument("--fa-cost", type=float, default=core.DEFAULT_FA_COST)
    parser.add_argument("--fr-cost", type=float, default=core.DEFAULT_FR_COST)
    parser.add_argument("--risk-alpha", type=float, default=core.DEFAULT_RISK_ALPHA)
    return parser.parse_args()


def download_once(url: str, destination: Path) -> None:
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    try:
        print(f"Downloading {destination.name}", flush=True)
        with urllib.request.urlopen(url, timeout=120) as response, partial.open("wb") as out:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        partial.replace(destination)
    finally:
        if partial.exists():
            partial.unlink()


def resolve_xqlfw_files(args: argparse.Namespace) -> tuple[Path, Path]:
    if args.download_xqlfw_dir:
        root = args.download_xqlfw_dir
        archive = root / "xqlfw_aligned_112.zip"
        pairs = root / "xqlfw_pairs.txt"
        download_once(XQLFW_BASE_URL + archive.name, archive)
        download_once(XQLFW_BASE_URL + pairs.name, pairs)
        return archive, pairs
    if not args.xqlfw_zip or not args.xqlfw_pairs:
        raise ValueError("XQLFW requires --xqlfw-zip and --xqlfw-pairs, or --download-xqlfw-dir")
    return args.xqlfw_zip, args.xqlfw_pairs


def decode_image(blob: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(blob)) as image:
        array = np.asarray(image.convert("RGB"))
    if array.shape != (112, 112, 3):
        raise ValueError(f"Expected aligned 112x112 RGB image; got {array.shape}")
    return array


def parse_xqlfw_pairs(path: Path) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    lines = [line.split() for line in path.read_text().splitlines() if line.strip()]
    if not lines or lines[0] != ["10", "300"]:
        raise ValueError("Expected the official XQLFW 10-fold / 300-pairs-per-class header")
    rows = lines[1:]
    if len(rows) != 6000:
        raise ValueError(f"Expected 6000 XQLFW pairs; found {len(rows)}")

    def filename(identity: str, index: str) -> str:
        if "/" in identity or "\\" in identity or int(index) < 1:
            raise ValueError("Invalid XQLFW identity or image index")
        return f"{identity}/{identity}_{int(index):04d}.jpg"

    paths_a, paths_b, labels, folds = [], [], [], []
    for i, row in enumerate(rows):
        same = i % 600 < 300
        if len(row) != (3 if same else 4):
            raise ValueError(f"Invalid XQLFW pair at row {i}")
        if same:
            a, b = filename(row[0], row[1]), filename(row[0], row[2])
        else:
            a, b = filename(row[0], row[1]), filename(row[2], row[3])
        paths_a.append(a)
        paths_b.append(b)
        labels.append(int(same))
        folds.append(i // 600)
    return paths_a, paths_b, np.asarray(labels, dtype=int), np.asarray(folds, dtype=int)


def load_xqlfw(archive: Path, pairs_file: Path,
               per_class_per_fold: int | None = None):
    paths_a, paths_b, labels, folds = parse_xqlfw_pairs(pairs_file)
    if per_class_per_fold is None:
        selected = np.arange(len(labels))
    else:
        if not 1 <= per_class_per_fold <= 300:
            raise ValueError("XQLFW smoke size must be between 1 and 300")
        rng = np.random.default_rng(core.SEED)
        selected = np.sort(np.concatenate([
            rng.choice(np.flatnonzero((folds == fold) & (labels == cls)),
                       per_class_per_fold, replace=False)
            for fold in range(10) for cls in (0, 1)
        ]))

    selected_a = [paths_a[i] for i in selected]
    selected_b = [paths_b[i] for i in selected]
    names = sorted(set(selected_a + selected_b))
    with zipfile.ZipFile(archive) as handle:
        members = {}
        for member in handle.namelist():
            parts = Path(member).parts
            if len(parts) >= 2 and member.lower().endswith(".jpg"):
                key = "/".join(parts[-2:])
                if key in members:
                    raise ValueError(f"Ambiguous XQLFW archive image: {key}")
                members[key] = member
        missing = set(names) - members.keys()
        if missing:
            raise FileNotFoundError(f"{len(missing)} XQLFW images missing, e.g. {sorted(missing)[:3]}")
        images = np.stack([decode_image(handle.read(members[name])) for name in names])

    lookup = {name: i for i, name in enumerate(names)}
    ia = np.asarray([lookup[name] for name in selected_a], dtype=int)
    ib = np.asarray([lookup[name] for name in selected_b], dtype=int)
    return images, ia, ib, labels[selected], folds[selected], selected


def official_splits(folds: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    return [
        (np.flatnonzero(folds != fold), np.flatnonzero(folds == fold))
        for fold in range(10)
    ]


def random_splits(labels: np.ndarray, seed: int = core.SEED):
    rng = np.random.RandomState(seed)
    splits = []
    for _ in range(core.N_SPLITS):
        calibration, test = [], []
        for cls in (0, 1):
            indices = rng.permutation(np.flatnonzero(labels == cls))
            midpoint = len(indices) // 2
            calibration.extend(indices[:midpoint])
            test.extend(indices[midpoint:])
        splits.append((np.sort(calibration), np.sort(test)))
    return splits


def prepare_dataset(args: argparse.Namespace, output: Path) -> dict:
    if args.dataset == "xqlfw":
        archive, pairs = resolve_xqlfw_files(args)
        images, ia, ib, labels, folds, selected = load_xqlfw(
            archive, pairs, args.smoke_pairs_per_class_per_fold
        )
        eval_a, eval_b = images[ia], images[ib]
        splits = official_splits(folds) if args.protocol == "official_10fold" else random_splits(labels)
        int8_path = args.int8_model
        if int8_path is None or not int8_path.is_file():
            raise ValueError("XQLFW requires an existing --int8-model")
        return dict(
            images=images, eval_a=eval_a, eval_b=eval_b, labels=labels,
            splits=splits, int8_path=int8_path, calibration_images=0,
            selected=selected, model_provenance="frozen INT8 model; LFW/XQLFW overlap may exist",
            pair_images=images, pair_ia=ia, pair_ib=ib,
        )

    if args.lfw_bin is None:
        raise ValueError("LFW requires --lfw-bin")
    img_a, img_b, labels = core.load_lfw_bin(args.lfw_bin, args.n_pairs)
    external_calibration = args.quant_calibration_bin is not None
    if external_calibration:
        calibration_images = core.load_calibration_images(args.quant_calibration_bin)
        eval_indices = np.arange(len(labels), dtype=int)
        eval_a, eval_b = img_a, img_b
        folds = np.arange(len(labels)) // 600
        if args.protocol == "official_10fold" and args.n_pairs is None:
            splits = official_splits(folds)
        else:
            splits = random_splits(labels)
        plan = None
    else:
        plan = core.make_leakage_free_plan(img_a, img_b, labels)
        calibration_images = plan["quant_calibration_images"]
        eval_indices = plan["evaluation_pair_indices"]
        eval_a, eval_b = img_a[eval_indices], img_b[eval_indices]
    local = {int(global_i): local_i for local_i, global_i in enumerate(eval_indices)}
    if not external_calibration and args.protocol == "official_10fold" and args.n_pairs is None:
        global_folds = np.arange(len(labels)) // 600
        splits = [
            (
                np.asarray([local[int(i)] for i in np.flatnonzero(global_folds != fold)
                            if int(i) in local], dtype=int),
                np.asarray([local[int(i)] for i in np.flatnonzero(global_folds == fold)
                            if int(i) in local], dtype=int),
            )
            for fold in range(10)
        ]
    elif not external_calibration:
        splits = []
        for calibration, test in plan["splits"]:
            splits.append((
                np.asarray([local[int(i)] for i in calibration], dtype=int),
                np.asarray([local[int(i)] for i in test], dtype=int),
            ))

    int8_path = args.int8_model if args.int8_model and args.int8_model.is_file() \
        else output / "w600k_r50_int8.onnx"
    if int8_path == output / "w600k_r50_int8.onnx":
        core.quantize_model(
            args.fp32_model, int8_path, calibration_images,
            output / "quant_report.json", threads=args.threads,
            force=args.force_requantize,
        )
    calibration_count = 0 if args.int8_model and args.int8_model.is_file() \
        else len(calibration_images)
    provenance = (
        "external separate calibration .bin"
        if external_calibration else
        "image-disjoint LFW quantization calibration holdout"
    )
    if args.int8_model and args.int8_model.is_file():
        provenance = "frozen --int8-model; calibration provenance supplied by caller"
    return dict(
        images=None, eval_a=eval_a, eval_b=eval_b, labels=labels[eval_indices],
        splits=splits, int8_path=int8_path,
        calibration_images=calibration_count,
        selected=eval_indices,
        model_provenance=provenance,
        pair_images=None, pair_ia=None, pair_ib=None,
    )


def score_pair_arrays(model, eval_a, eval_b):
    return core.pair_scores(model, eval_a, eval_b)


def score_unique_pairs(model, images: np.ndarray, ia: np.ndarray,
                       ib: np.ndarray) -> np.ndarray:
    """Embed each unique XQLFW image once, then form pair cosine scores."""
    embeddings = model.embed(images)
    return np.sum(embeddings[ia] * embeddings[ib], axis=1)


def save_tradeoff_plot(frame, path: Path, title: str) -> None:
    import matplotlib.pyplot as plt

    groups = {
        "Margin": frame[frame.system.str.startswith("Two-tier")],
        "Learned": frame[frame.system.str.startswith("Learned disagreement")],
        "Quality": frame[frame.system.str.startswith("Quality-only")],
        "Risk": frame[frame.system.str.startswith("Risk-controlled budget")],
        "Random": frame[frame.system.str.startswith("Random")],
    }
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for name, group in groups.items():
        if group.empty:
            continue
        axes[0].plot(100 * group.escalation, group.accuracy, "o-", label=name)
        axes[1].plot(100 * group.escalation, group.TAR, "o-", label=name)
        axes[2].plot(100 * group.escalation, group.agreement_FP32, "o-", label=name)
    for ax, metric in zip(axes, ("accuracy", "TAR", "agreement_FP32")):
        ax.set(xlabel="Actual escalation (%)", ylabel=metric, title=metric)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def expected_calibration_error(probabilities: np.ndarray, targets: np.ndarray,
                               bins: int = 10) -> float:
    probabilities = np.asarray(probabilities, dtype=float)
    targets = np.asarray(targets, dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    error = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        mask = ((probabilities >= low) &
                ((probabilities < high) if high < 1.0 else (probabilities <= high)))
        if np.any(mask):
            error += mask.mean() * abs(probabilities[mask].mean() - targets[mask].mean())
    return float(error)


def scheduler_diagnostics(s8, s32, labels, static_features, splits, args):
    """Generate held-out disagreement calibration and empirical risk checks."""
    rows = []
    for split_number, (calibration, test) in enumerate(splits):
        y_cal = labels[calibration]
        tau8 = core.threshold_at_far(s8[calibration][y_cal == 0], core.FAR_TARGET)
        tau32 = core.threshold_at_far(s32[calibration][y_cal == 0], core.FAR_TARGET)
        estimator_indices, policy_indices = core.split_scheduler_calibration(
            calibration, core.SEED + split_number
        )
        features = core.scheduler_features(static_features, s8, tau8)
        models = core.fit_disagreement_estimators(
            features, s8, s32, tau8, tau32, estimator_indices,
            core.SEED + split_number
        )
        p_disagreement = core.positive_probability(models["symmetric"], features)
        predicted_risk = core.directional_risk(
            models, features, s8, tau8, args.fa_cost, args.fr_cost
        )
        q_test = s8[test] >= tau8
        f_test = s32[test] >= tau32
        actual_disagreement = (q_test != f_test).astype(float)
        actual_loss = core.realized_directional_loss(
            s8[test], s32[test], tau8, tau32, args.fa_cost, args.fr_cost
        )
        policy_loss = core.realized_directional_loss(
            s8[policy_indices], s32[policy_indices], tau8, tau32,
            args.fa_cost, args.fr_cost
        )
        risk_cutoff = core.conformal_risk_threshold(
            predicted_risk[policy_indices], policy_loss, args.risk_alpha
        )
        escalated = predicted_risk[test] >= risk_cutoff
        residual_test_loss = np.where(escalated, 0.0, actual_loss)
        abs_score_error = np.abs(s8[test] - s32[test])
        rows.append({
            "split": split_number,
            "n_estimator": int(len(estimator_indices)),
            "n_policy": int(len(policy_indices)),
            "fit_disagreement_rate": float(np.mean(
                (s8[estimator_indices] >= tau8) !=
                (s32[estimator_indices] >= tau32)
            )),
            "test_disagreement_rate": float(actual_disagreement.mean()),
            "disagreement_ece": expected_calibration_error(
                p_disagreement[test], actual_disagreement
            ),
            "disagreement_brier": float(np.mean(
                (p_disagreement[test] - actual_disagreement) ** 2
            )),
            "risk_ece": expected_calibration_error(
                predicted_risk[test], actual_loss
            ),
            "risk_brier": float(np.mean(
                (predicted_risk[test] - actual_loss) ** 2
            )),
            "risk_cutoff": float(risk_cutoff),
            "risk_escalation": float(escalated.mean()),
            "risk_test_residual": float(residual_test_loss.mean()),
            "risk_target_alpha": float(args.risk_alpha),
            "risk_target_met": bool(residual_test_loss.mean() <= args.risk_alpha),
            "abs_score_error_mean": float(abs_score_error.mean()),
            "abs_score_error_p95": float(np.quantile(abs_score_error, 0.95)),
            "abs_score_error_max": float(abs_score_error.max()),
        })
    return rows


def fold_bootstrap_intervals(frame, metrics, repetitions=5000, seed=core.SEED):
    """Bootstrap across official/random folds for descriptive uncertainty intervals."""
    rng = np.random.RandomState(seed)
    output = []
    for system, group in frame.groupby("system", sort=False):
        per_split = group.groupby("split")[metrics].mean()
        values = per_split.to_numpy(dtype=float)
        if len(values) == 0:
            continue
        sampled = values[rng.randint(0, len(values), size=(repetitions, len(values)))]
        means = sampled.mean(axis=1)
        point = values.mean(axis=0)
        low = np.quantile(means, 0.025, axis=0)
        high = np.quantile(means, 0.975, axis=0)
        for index, metric in enumerate(metrics):
            output.append({
                "system": system, "metric": metric,
                "mean": float(point[index]),
                "ci_low": float(low[index]), "ci_high": float(high[index]),
                "n_splits": int(len(values)),
            })
    return output


def main() -> None:
    args = parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    data = prepare_dataset(args, output)
    eval_a, eval_b = data["eval_a"], data["eval_b"]
    labels = data["labels"]
    print(f"Dataset: {args.dataset} | protocol: {args.protocol}")
    print(f"Loaded {len(labels)} pairs")
    print(f"Quantization calibration images: {data['calibration_images']}")

    fp32 = core.OrtEmbedder(args.fp32_model, args.threads)
    int8 = core.OrtEmbedder(data["int8_path"], args.threads)
    static_features = core.pair_quality_features(eval_a, eval_b)
    scores_path = output / "scores.npz"
    if scores_path.exists() and not args.force_requantize:
        cached = np.load(scores_path, allow_pickle=False)
        if np.array_equal(cached["labels"], labels):
            s32, s8 = cached["s_fp32"], cached["s_int8"]
        else:
            if data["pair_images"] is not None:
                s32 = score_unique_pairs(fp32, data["pair_images"],
                                         data["pair_ia"], data["pair_ib"])
                s8 = score_unique_pairs(int8, data["pair_images"],
                                        data["pair_ia"], data["pair_ib"])
            else:
                s32 = score_pair_arrays(fp32, eval_a, eval_b)
                s8 = score_pair_arrays(int8, eval_a, eval_b)
    else:
        started = time.perf_counter()
        if data["pair_images"] is not None:
            s32 = score_unique_pairs(fp32, data["pair_images"],
                                     data["pair_ia"], data["pair_ib"])
        else:
            s32 = score_pair_arrays(fp32, eval_a, eval_b)
        print(f"FP32 scoring finished in {time.perf_counter() - started:.1f}s")
        started = time.perf_counter()
        if data["pair_images"] is not None:
            s8 = score_unique_pairs(int8, data["pair_images"],
                                    data["pair_ia"], data["pair_ib"])
        else:
            s8 = score_pair_arrays(int8, eval_a, eval_b)
        print(f"INT8 scoring finished in {time.perf_counter() - started:.1f}s")
    np.savez(scores_path, s_fp32=s32, s_int8=s8, labels=labels)

    c1 = c2 = float("nan")
    if not args.skip_benchmark:
        c1 = core.benchmark_pair_cost(int8, eval_a)
        c2 = core.benchmark_pair_cost(fp32, eval_a)
        print(f"INT8 pair cost: {c1:.2f} ms; FP32 pair cost: {c2:.2f} ms")

    rows = []
    threshold_rows = []
    for split_number, (calibration, test) in enumerate(data["splits"]):
        if not len(calibration) or not len(test):
            raise ValueError(f"Empty calibration/test fold at split {split_number}")
        cal_labels = labels[calibration]
        tau8 = core.threshold_at_far(s8[calibration][cal_labels == 0], core.FAR_TARGET)
        tau32 = core.threshold_at_far(s32[calibration][cal_labels == 0], core.FAR_TARGET)
        threshold_rows.append({
            "split": split_number, "tau_fp32": tau32, "tau_int8": tau8,
            "calibration_FAR_fp32": float(np.mean(s32[calibration][cal_labels == 0] >= tau32)),
            "calibration_FAR_int8": float(np.mean(s8[calibration][cal_labels == 0] >= tau8)),
        })
        split_rows = core.evaluate_split(
            s8, s32, labels, calibration, test, c1, c2, static_features,
            fa_cost=args.fa_cost, fr_cost=args.fr_cost,
            risk_alpha=args.risk_alpha, scheduler_seed=core.SEED + split_number,
        )
        for row in split_rows:
            row["split"] = split_number
            row["dataset"] = args.dataset
            row["protocol"] = args.protocol
            rows.append(row)

    import pandas as pd
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "all_splits.csv", index=False)
    metrics = [
        "accuracy", "TAR", "FAR", "agreement_FP32", "escalation",
        "estimated_latency_ms", "estimated_speedup", "corrected_vs_INT8",
        "introduced_vs_INT8", "accuracy_gain_pp",
    ]
    frame.groupby("system", sort=False)[metrics].mean().to_csv(output / "summary_mean.csv")
    frame.groupby("system", sort=False)[metrics].std().to_csv(output / "summary_std.csv")
    pd.DataFrame(threshold_rows).to_csv(output / "thresholds.csv", index=False)
    paired = frame.groupby("system", sort=False)[
        ["corrected_vs_INT8", "introduced_vs_INT8"]
    ].sum()
    paired["net_corrected"] = paired.corrected_vs_INT8 - paired.introduced_vs_INT8
    paired["accuracy_gain_pp"] = frame.groupby("system", sort=False)[
        "accuracy_gain_pp"
    ].mean()
    paired.to_csv(output / "paired_changes.csv")
    ci_metrics = ["accuracy", "TAR", "FAR", "agreement_FP32",
                  "escalation", "accuracy_gain_pp"]
    pd.DataFrame(fold_bootstrap_intervals(frame, ci_metrics)).to_csv(
        output / "bootstrap_ci.csv", index=False
    )
    pd.DataFrame(scheduler_diagnostics(
        s8, s32, labels, static_features, data["splits"], args
    )).to_csv(output / "scheduler_diagnostics.csv", index=False)
    save_tradeoff_plot(frame, output / "tradeoffs.png", f"{args.dataset.upper()} | {args.protocol}")

    metadata = {
        "dataset": args.dataset,
        "protocol": args.protocol,
        "n_pairs": int(len(labels)),
        "n_splits": int(len(data["splits"])),
        "far_target": core.FAR_TARGET,
        "budgets": core.BUDGETS,
        "fa_cost": args.fa_cost,
        "fr_cost": args.fr_cost,
        "risk_alpha": args.risk_alpha,
        "int8_calibration_images": data["calibration_images"],
        "model_provenance": data["model_provenance"],
        "fp32_mb": args.fp32_model.stat().st_size / 1e6,
        "int8_mb": data["int8_path"].stat().st_size / 1e6,
        "int8_pair_ms": c1,
        "fp32_pair_ms": c2,
        "auc_fp32": float(__import__("sklearn.metrics").metrics.roc_auc_score(labels, s32)),
        "auc_int8": float(__import__("sklearn.metrics").metrics.roc_auc_score(labels, s8)),
        "identity_disjoint": False,
    }
    (output / "meta.json").write_text(json.dumps(metadata, indent=2, allow_nan=True))
    print(f"Saved hybrid results to {output.resolve()}")


if __name__ == "__main__":
    main()
