#!/usr/bin/env python3
"""Read-only threshold sensitivity analysis for finalized DRA-Pillars runs.

The model is evaluated once per finalized checkpoint with the recorded
post-NMS configuration (including nms_score_threshold=0.05).  Requested
operating thresholds are then applied to the final prediction list.  This
keeps NMS, split, evaluator, metric, and checkpoint fixed while making the
threshold sweep reproducible without touching source or run artifacts.
"""

from __future__ import annotations

import argparse
import csv
import gc
import gzip
import hashlib
import json
import os
import pickle
import shutil
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


THRESHOLDS = [0.01, 0.03, 0.05, 0.07, 0.10, 0.15, 0.20]
EXPERIMENTS = {
    "E00": ("E00_baseline_mish_standard", [0, 1, 2]),
    "E04": ("E04_full_daca_agff_ra_decoupled", [0, 1, 2]),
}
EXPECTED_PROTOCOL = {
    "metric": "Car_3d_AP_R40",
    "final_iteration": 299200,
    "class_name": "Car",
    "metric_type": "3d",
    "recall_type": "R40",
    "iou_threshold": 0.7,
    "nms_score_threshold": 0.05,
    "nms_pre_max_size": 1000,
    "nms_post_max_size": 300,
    "nms_iou_threshold": 0.5,
    "evaluation_batch_size": 2,
    "evaluation_num_workers": 2,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def csv_write(path: Path, rows, fieldnames) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def protocol_from_run(run_dir: Path) -> dict:
    protocol_path = run_dir / "evaluation_protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    for key, expected in EXPECTED_PROTOCOL.items():
        actual = protocol.get(key)
        if actual != expected:
            raise RuntimeError(
                f"Protocol mismatch in {protocol_path}: {key}={actual!r}, "
                f"expected {expected!r}"
            )
    return protocol


def checkpoint_info(run_dir: Path) -> dict:
    checkpoint = run_dir / "checkpoints" / "iter_299200" / "model.pdparams"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    manifest_path = run_dir / "experiment_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = [
        item
        for item in manifest.get("checkpoints", [])
        if item.get("role") == "final_model" and item.get("iteration") == 299200
    ]
    if len(entries) != 1:
        raise RuntimeError(f"Expected one final checkpoint entry in {manifest_path}")
    expected_hash = entries[0].get("sha256")
    actual_hash = sha256_file(checkpoint)
    if expected_hash != actual_hash:
        raise RuntimeError(
            f"Checkpoint hash mismatch for {checkpoint}: {actual_hash} != {expected_hash}"
        )
    return {
        "path": str(checkpoint),
        "sha256": actual_hash,
        "bytes": checkpoint.stat().st_size,
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
    }


def filter_annos(annos: list[dict], threshold: float) -> list[dict]:
    """Filter only final prediction rows; preserve evaluator input schema."""
    filtered = []
    for anno in annos:
        scores = np.asarray(anno["score"])
        mask = scores >= threshold
        item = {}
        for key, value in anno.items():
            if isinstance(value, np.ndarray) and value.ndim > 0 and value.shape[0] == scores.shape[0]:
                item[key] = value[mask]
            else:
                item[key] = value
        filtered.append(item)
    return filtered


def extract_car_3d_ap(result: dict) -> list[float]:
    if "Car" not in result:
        raise RuntimeError(f"Car metrics missing from evaluator result: {result.keys()}")
    for _, metrics in result["Car"].items():
        if "3d" in metrics:
            values = np.asarray(metrics["3d"], dtype=float).reshape(-1)
            if values.size < 3:
                break
            return [float(values[0]), float(values[1]), float(values[2])]
    raise RuntimeError("Car 3D AP values missing from evaluator result")


def evaluate_checkpoint(run_dir: Path, output_dir: Path) -> tuple[list[dict], dict]:
    """Run canonical inference once, then evaluate all requested thresholds."""
    # Imports are intentionally local so this module can be inspected on the host.
    import paddle
    from paddle.io import DataLoader

    sys.path.insert(0, "/recovery/src")
    from paddle3d.apis.config import Config
    from paddle3d.apis.pipeline import validation_step
    from paddle3d.datasets.kitti.kitti_metric import KittiMetric
    from paddle3d.thirdparty import kitti_eval
    from paddle3d.utils.checkpoint import load_pretrained_model

    protocol = protocol_from_run(run_dir)
    ckpt = checkpoint_info(run_dir)
    resolved_config = run_dir / "resolved_config.yaml"
    if not resolved_config.is_file():
        raise FileNotFoundError(resolved_config)

    # The call mirrors src/tools/evaluate.py: same resolved config, batch size,
    # workers, worker seed, validation dataset, collate function, and evaluator.
    cfg = Config(path=str(resolved_config), batch_size=EXPECTED_PROTOCOL["evaluation_batch_size"])
    if cfg.dic["model"]["head"]["nms_score_threshold"] != EXPECTED_PROTOCOL["nms_score_threshold"]:
        raise RuntimeError("Resolved config NMS score threshold is not 0.05")
    if cfg.dic["model"]["head"]["nms_pre_max_size"] != EXPECTED_PROTOCOL["nms_pre_max_size"]:
        raise RuntimeError("Resolved config NMS pre limit mismatch")
    if cfg.dic["model"]["head"]["nms_post_max_size"] != EXPECTED_PROTOCOL["nms_post_max_size"]:
        raise RuntimeError("Resolved config NMS post limit mismatch")
    if cfg.dic["model"]["head"]["nms_iou_threshold"] != EXPECTED_PROTOCOL["nms_iou_threshold"]:
        raise RuntimeError("Resolved config NMS IoU mismatch")
    split_hash = cfg.dic["dataset"]["split_hash"]
    if split_hash != "5101a9c62928385f577042fefa6585a725e3567f482309d713b451bdfddb289b":
        raise RuntimeError(f"Unexpected split hash: {split_hash}")

    def worker_init_fn(worker_id):
        np.random.seed(1024)

    if paddle.device.get_device().startswith("cpu") and paddle.is_compiled_with_cuda():
        paddle.set_device("gpu:0")
    model = cfg.model
    load_pretrained_model(model, str(ckpt["path"]))
    metric_obj = cfg.val_dataset.metric
    loader = DataLoader(
        cfg.val_dataset,
        batch_size=EXPECTED_PROTOCOL["evaluation_batch_size"],
        shuffle=False,
        drop_last=False,
        num_workers=EXPECTED_PROTOCOL["evaluation_num_workers"],
        worker_init_fn=worker_init_fn,
        collate_fn=model.collate_fn,
    )

    started = time.time()
    model.eval()
    for sample in loader:
        result = validation_step(model, sample)
        metric_obj.update(predictions=result, ground_truths=sample)

    # Convert through the exact KittiMetric conversion used by Trainer.evaluate.
    if not isinstance(metric_obj, KittiMetric):
        raise RuntimeError(f"Unexpected metric type: {type(metric_obj)}")
    gt_annos = metric_obj._parse_gt_to_eval_format(metric_obj.gt_annos)
    dt_annos = metric_obj._parse_predictions_to_eval_format(metric_obj.predictions)
    if len(gt_annos) != len(dt_annos):
        raise RuntimeError("Ground-truth/prediction sample count mismatch")

    # Save a compressed, derived prediction cache for auditability.  It is never
    # written under runs/ and contains only the evaluator-format arrays.
    cache_dir = output_dir / "prediction_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_name = f"{run_dir.parent.name}_{run_dir.name}.pkl.gz"
    cache_path = cache_dir / cache_name
    with gzip.open(cache_path, "wb", compresslevel=6) as handle:
        pickle.dump({"gt_annos": gt_annos, "dt_annos": dt_annos}, handle, protocol=4)

    rows = []
    for threshold in THRESHOLDS:
        filtered = filter_annos(dt_annos, threshold)
        result = kitti_eval(
            gt_annos,
            filtered,
            current_classes=["Car"],
            metric_types=["3d"],
            recall_type="R40",
        )
        ap_easy, ap_moderate, ap_hard = extract_car_3d_ap(result)
        n_predictions = int(sum(np.asarray(item["score"]).shape[0] for item in filtered))
        rows.append(
            {
                "experiment": run_dir.parent.name.split("_")[0],
                "experiment_id": run_dir.parent.name,
                "seed": int(run_dir.name.replace("seed", "")),
                "checkpoint_iteration": 299200,
                "checkpoint_sha256": ckpt["sha256"],
                "threshold": f"{threshold:.2f}",
                "threshold_value": threshold,
                "n_predictions": n_predictions,
                "ap_r40_easy": ap_easy,
                "ap_r40_moderate": ap_moderate,
                "ap_r40_hard": ap_hard,
            }
        )

    # Reproduce the locked evaluator result at the canonical threshold exactly.
    locked = [row for row in rows if row["threshold_value"] == 0.05][0]
    metrics_path = run_dir / "metrics.json"
    finalized = json.loads(metrics_path.read_text(encoding="utf-8"))["metrics"]
    checks = {
        "easy_abs_error": abs(locked["ap_r40_easy"] - finalized["AP_R40_Easy"]),
        "moderate_abs_error": abs(locked["ap_r40_moderate"] - finalized["AP_R40_Moderate"]),
        "hard_abs_error": abs(locked["ap_r40_hard"] - finalized["AP_R40_Hard"]),
    }
    checks["matches_finalized_metrics"] = all(value <= 1e-6 for value in checks.values())
    if not checks["matches_finalized_metrics"]:
        raise RuntimeError(f"0.05 AP does not reproduce finalized metrics for {run_dir}: {checks}")

    local_csv = output_dir / "per_seed" / f"{run_dir.parent.name}_seed{run_dir.name[-1]}.csv"
    local_csv.parent.mkdir(parents=True, exist_ok=True)
    csv_write(local_csv, rows, list(rows[0].keys()))
    write_json(
        output_dir / "per_seed" / f"{run_dir.parent.name}_seed{run_dir.name[-1]}_check.json",
        {
            "run_dir": str(run_dir),
            "checkpoint": ckpt,
            "protocol": protocol,
            "resolved_config_sha256": sha256_file(resolved_config),
            "finalized_metrics": finalized,
            "reproduction_check": checks,
            "prediction_cache": str(cache_path),
            "elapsed_seconds": time.time() - started,
        },
    )

    # Release model/loader before loading the next checkpoint.
    del loader, metric_obj, model, cfg
    gc.collect()
    if hasattr(paddle.device, "cuda") and hasattr(paddle.device.cuda, "empty_cache"):
        paddle.device.cuda.empty_cache()
    return rows, {
        "run_dir": str(run_dir),
        "checkpoint": ckpt,
        "protocol": protocol,
        "resolved_config_sha256": sha256_file(resolved_config),
        "finalized_metrics": finalized,
        "reproduction_check": checks,
        "prediction_cache": str(cache_path),
    }


def aggregate(rows: list[dict], output_dir: Path) -> tuple[list[dict], list[dict], dict]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["experiment"], row["threshold_value"])].append(row)

    summary = []
    for (experiment, threshold), group in sorted(grouped.items()):
        out = {"experiment": experiment, "threshold": f"{threshold:.2f}", "threshold_value": threshold, "n_seeds": len(group)}
        for metric in ("easy", "moderate", "hard"):
            values = np.asarray([item[f"ap_r40_{metric}"] for item in group], dtype=float)
            out[f"{metric}_mean"] = float(values.mean())
            out[f"{metric}_sd"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        summary.append(out)

    by_key = {(row["experiment"], row["seed"], row["threshold_value"]): row for row in rows}
    differences = []
    for threshold in THRESHOLDS:
        for seed in (0, 1, 2):
            e00 = by_key[("E00", seed, threshold)]
            e04 = by_key[("E04", seed, threshold)]
            differences.append(
                {
                    "threshold": f"{threshold:.2f}",
                    "threshold_value": threshold,
                    "seed": seed,
                    "easy_delta_e04_minus_e00": e04["ap_r40_easy"] - e00["ap_r40_easy"],
                    "moderate_delta_e04_minus_e00": e04["ap_r40_moderate"] - e00["ap_r40_moderate"],
                    "hard_delta_e04_minus_e00": e04["ap_r40_hard"] - e00["ap_r40_hard"],
                }
            )

    difference_summary = []
    for threshold in THRESHOLDS:
        group = [item for item in differences if item["threshold_value"] == threshold]
        out = {"threshold": f"{threshold:.2f}", "threshold_value": threshold}
        for metric in ("easy", "moderate", "hard"):
            values = np.asarray([item[f"{metric}_delta_e04_minus_e00"] for item in group], dtype=float)
            out[f"{metric}_delta_mean"] = float(values.mean())
            out[f"{metric}_delta_sd"] = float(values.std(ddof=1))
            out[f"{metric}_all_seeds_positive"] = bool(np.all(values > 0.0))
            out[f"{metric}_positive_seed_count"] = int(np.sum(values > 0.0))
        out["all_metrics_all_seeds_positive"] = bool(
            all(out[f"{metric}_all_seeds_positive"] for metric in ("easy", "moderate", "hard"))
        )
        difference_summary.append(out)

    summary_fields = list(summary[0].keys())
    csv_write(output_dir / "mean_sd_across_seeds.csv", summary, summary_fields)
    csv_write(output_dir / "paired_seed_differences.csv", differences, list(differences[0].keys()))
    csv_write(output_dir / "e04_minus_e00_summary.csv", difference_summary, list(difference_summary[0].keys()))

    threshold_map = {item["threshold_value"]: item for item in difference_summary}
    comparison = {}
    for threshold in (0.05, 0.15):
        item = threshold_map[threshold]
        comparison[f"threshold_{threshold:.2f}"] = {
            "mean_delta": {metric: item[f"{metric}_delta_mean"] for metric in ("easy", "moderate", "hard")},
            "sd_delta": {metric: item[f"{metric}_delta_sd"] for metric in ("easy", "moderate", "hard")},
            "positive_seed_count": {metric: item[f"{metric}_positive_seed_count"] for metric in ("easy", "moderate", "hard")},
            "all_metrics_all_seeds_positive": item["all_metrics_all_seeds_positive"],
        }
    write_json(output_dir / "comparison_at_005_vs_015.json", comparison)
    return summary, differences, {"difference_summary": difference_summary, "comparison": comparison}


def make_plots(rows: list[dict], output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})
    metric_specs = [("easy", "Easy"), ("moderate", "Moderate"), ("hard", "Hard")]
    for experiment in ("E00", "E04"):
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharex=True)
        for ax, (metric, label) in zip(axes, metric_specs):
            for seed in (0, 1, 2):
                group = sorted(
                    [row for row in rows if row["experiment"] == experiment and row["seed"] == seed],
                    key=lambda item: item["threshold_value"],
                )
                ax.plot(
                    [item["threshold_value"] for item in group],
                    [item[f"ap_r40_{metric}"] for item in group],
                    marker="o",
                    linewidth=1.4,
                    markersize=3.5,
                    label=f"seed {seed}",
                )
            ax.set_title(label)
            ax.set_xlabel("Score threshold")
            ax.set_ylabel("AP_R40 (%)")
            ax.set_xticks(THRESHOLDS)
            ax.set_xticklabels([f"{value:.2f}" for value in THRESHOLDS], rotation=45, ha="right")
            ax.grid(True, alpha=0.25)
        axes[-1].legend(frameon=False, loc="best")
        fig.suptitle(f"{experiment} threshold sensitivity", y=1.02)
        fig.tight_layout()
        fig.savefig(output_dir / f"per_seed_curves_{experiment}.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharex=True)
    for ax, (metric, label) in zip(axes, metric_specs):
        for experiment, color in (("E00", "#1f77b4"), ("E04", "#d62728")):
            means = []
            sds = []
            for threshold in THRESHOLDS:
                group = [row for row in rows if row["experiment"] == experiment and row["threshold_value"] == threshold]
                values = np.asarray([row[f"ap_r40_{metric}"] for row in group], dtype=float)
                means.append(values.mean())
                sds.append(values.std(ddof=1))
            x = np.asarray(THRESHOLDS)
            mean = np.asarray(means)
            sd = np.asarray(sds)
            ax.plot(x, mean, marker="o", linewidth=1.6, markersize=3.5, color=color, label=experiment)
            ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.14, linewidth=0)
        ax.set_title(label)
        ax.set_xlabel("Score threshold")
        ax.set_ylabel("AP_R40 (%)")
        ax.set_xticks(THRESHOLDS)
        ax.set_xticklabels([f"{value:.2f}" for value in THRESHOLDS], rotation=45, ha="right")
        ax.grid(True, alpha=0.25)
    axes[-1].legend(frameon=False, loc="best")
    fig.suptitle("Mean $\\pm$ sample SD across seeds", y=1.02)
    fig.tight_layout()
    fig.savefig(output_dir / "mean_sd_curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recovery-root", default="/recovery", type=Path)
    parser.add_argument("--output-dir", default="/analysis", type=Path)
    args = parser.parse_args()
    recovery_root = args.recovery_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    run_records = []
    for short_name, (experiment_id, seeds) in EXPERIMENTS.items():
        for seed in seeds:
            run_dir = recovery_root / "runs" / experiment_id / f"seed{seed}"
            rows, record = evaluate_checkpoint(run_dir, output_dir)
            all_rows.extend(rows)
            run_records.append({"experiment": short_name, "experiment_id": experiment_id, "seed": seed, **record})

    fields = list(all_rows[0].keys())
    csv_write(output_dir / "all_threshold_results.csv", all_rows, fields)
    summary, differences, derived = aggregate(all_rows, output_dir)
    make_plots(all_rows, output_dir)

    # Record the exact generated artifact inventory and immutable-input hashes.
    immutable_inputs = []
    for _, (experiment_id, seeds) in EXPERIMENTS.items():
        for seed in seeds:
            run_dir = recovery_root / "runs" / experiment_id / f"seed{seed}"
            for relative in (
                "resolved_config.yaml",
                "evaluation_protocol.json",
                "experiment_manifest.json",
                "metrics.json",
                "checkpoints/iter_299200/model.pdparams",
            ):
                path = run_dir / relative
                immutable_inputs.append({"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size})
    write_json(output_dir / "provenance.json", {
        "analysis": "read_only_inference_threshold_sensitivity",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "container_image": os.environ.get("DRA_RUNTIME_IMAGE", "unrecorded"),
        "container_image_id": os.environ.get("DRA_RUNTIME_IMAGE_ID", "unrecorded"),
        "source_root": str(recovery_root / "src"),
        "dataset_root": str(recovery_root / "data" / "KITTI"),
        "mounted_validation_split": {
            "path": str(recovery_root / "data" / "KITTI" / "ImageSets" / "val.txt"),
            "count": len((recovery_root / "data" / "KITTI" / "ImageSets" / "val.txt").read_text(encoding="utf-8").splitlines()),
            "sha256": sha256_file(recovery_root / "data" / "KITTI" / "ImageSets" / "val.txt"),
        },
        "thresholds": THRESHOLDS,
        "threshold_semantics": "post-NMS score filter; configured pre-NMS nms_score_threshold remains 0.05",
        "below_floor_semantics": "0.01 and 0.03 retain the same predictions as 0.05 because inference emits no score below the locked 0.05 floor",
        "protocol": EXPECTED_PROTOCOL,
        "split_hash": "5101a9c62928385f577042fefa6585a725e3567f482309d713b451bdfddb289b",
        "runs": run_records,
        "immutable_input_hashes": immutable_inputs,
        "artifacts": sorted(str(path.relative_to(output_dir)) for path in output_dir.rglob("*") if path.is_file()),
    })

    # A machine-readable final summary supports a concise human report.
    write_json(output_dir / "summary.json", {
        "thresholds": THRESHOLDS,
        "mean_sd": summary,
        "paired_seed_differences": differences,
        "derived": derived,
    })
    print(json.dumps({"status": "ok", "rows": len(all_rows), "output_dir": str(output_dir)}, sort_keys=True))


if __name__ == "__main__":
    main()
