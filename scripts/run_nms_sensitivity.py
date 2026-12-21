#!/usr/bin/env python3
"""Read-only NMS sensitivity analysis for finalized E00 and E04 checkpoints.

Inference uses each finalized iter_299200 checkpoint exactly once.  The script
captures the candidate list after the locked 0.05 score filter and before NMS,
then reapplies the repository's rotate_nms_pcdet implementation for a fixed
common grid.  No source, config, completed run, manifest, or checkpoint is
written by this analysis.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


IOU_THRESHOLDS = (0.4, 0.5, 0.6)
PRE_MAX_SIZES = (500, 1000)
POST_MAX_SIZES = (100, 300)
SETTINGS = tuple(
    (iou_threshold, pre_max_size, post_max_size)
    for iou_threshold in IOU_THRESHOLDS
    for pre_max_size in PRE_MAX_SIZES
    for post_max_size in POST_MAX_SIZES
)
REFERENCE_SETTING = (0.5, 1000, 300)
EXPERIMENTS = {
    "E00": ("E00_baseline_mish_standard", (0, 1, 2)),
    "E04": ("E04_full_daca_agff_ra_decoupled", (0, 1, 2)),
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
SPLIT_HASH = "5101a9c62928385f577042fefa6585a725e3567f482309d713b451bdfddb289b"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise RuntimeError(f"No rows to write to {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def setting_name(setting: tuple[float, int, int]) -> str:
    iou_threshold, pre_max_size, post_max_size = setting
    return f"iou_{iou_threshold:.1f}_pre_{pre_max_size}_post_{post_max_size}"


def setting_values(setting: tuple[float, int, int]) -> dict:
    iou_threshold, pre_max_size, post_max_size = setting
    return {
        "nms_iou_threshold": iou_threshold,
        "nms_pre_max_size": pre_max_size,
        "nms_post_max_size": post_max_size,
        "nms_setting": setting_name(setting),
    }


def protocol_from_run(run_dir: Path) -> dict:
    protocol_path = run_dir / "evaluation_protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    for key, expected in EXPECTED_PROTOCOL.items():
        actual = protocol.get(key)
        if actual != expected:
            raise RuntimeError(
                f"Protocol mismatch in {protocol_path}: {key}={actual!r}, expected {expected!r}"
            )
    return protocol


def checkpoint_info(run_dir: Path) -> dict:
    checkpoint_path = run_dir / "checkpoints" / "iter_299200" / "model.pdparams"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    manifest_path = run_dir / "experiment_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    matches = [
        item
        for item in manifest.get("checkpoints", [])
        if item.get("role") == "final_model" and item.get("iteration") == 299200
    ]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one final model entry in {manifest_path}")
    expected_hash = matches[0].get("sha256")
    actual_hash = sha256_file(checkpoint_path)
    if actual_hash != expected_hash:
        raise RuntimeError(
            f"Checkpoint hash mismatch for {checkpoint_path}: {actual_hash} != {expected_hash}"
        )
    return {
        "path": str(checkpoint_path),
        "sha256": actual_hash,
        "bytes": checkpoint_path.stat().st_size,
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
    }


def extract_car_3d_ap(result: dict) -> tuple[float, float, float]:
    class_metrics = result.get("Car")
    if class_metrics is None:
        raise RuntimeError("Car metrics absent from evaluator result")
    for _, metrics in class_metrics.items():
        values = metrics.get("3d")
        if values is not None:
            values = np.asarray(values, dtype=float).reshape(-1)
            if len(values) >= 3:
                return float(values[0]), float(values[1]), float(values[2])
    raise RuntimeError("Car 3D AP_R40 values absent from evaluator result")


def annotation_max_abs_error(left: list[dict], right: list[dict]) -> float:
    """Compare evaluator-format predictions without relying on object identity."""
    if len(left) != len(right):
        raise RuntimeError(f"Prediction count mismatch: {len(left)} != {len(right)}")
    maximum = 0.0
    for index, (left_anno, right_anno) in enumerate(zip(left, right)):
        if set(left_anno) != set(right_anno):
            raise RuntimeError(f"Prediction key mismatch at sample {index}")
        for key in left_anno:
            left_value = np.asarray(left_anno[key])
            right_value = np.asarray(right_anno[key])
            if left_value.shape != right_value.shape:
                raise RuntimeError(
                    f"Prediction shape mismatch at sample {index}, key {key}: "
                    f"{left_value.shape} != {right_value.shape}"
                )
            if left_value.dtype.kind in "OUS" or right_value.dtype.kind in "OUS":
                if not np.array_equal(left_value, right_value):
                    raise RuntimeError(f"Prediction label mismatch at sample {index}, key {key}")
            elif left_value.size:
                maximum = max(maximum, float(np.max(np.abs(left_value - right_value))))
    return maximum


def prepare_candidates(head, box_preds, cls_preds, dir_preds, anchors_mask):
    """Mirror SSDHead._single_post_process through the input to rotate NMS."""
    import paddle
    import paddle.nn.functional as functional

    box_preds = box_preds[anchors_mask]
    cls_preds = cls_preds[anchors_mask]
    if head.encode_background_as_zeros:
        class_confidences = functional.sigmoid(cls_preds)
    else:
        class_confidences = functional.sigmoid(cls_preds[..., 1:])
    scores = class_confidences.max(-1)
    labels = class_confidences.argmax(-1)

    kept = scores >= head.nms_score_threshold
    if head._limit_pred:
        distance_kept = (
            (box_preds[..., :3] >= head.pred_center_limit_range[:3]).all(1)
            & (box_preds[..., :3] <= head.pred_center_limit_range[3:]).all(1)
        )
        kept = kept & distance_kept

    if not bool(kept.any()):
        return {
            "boxes": paddle.zeros([0, head.box_code_size], dtype="float32"),
            "scores": paddle.zeros([0], dtype="float32"),
            "labels": paddle.zeros([0], dtype="int64"),
        }

    boxes = box_preds[kept]
    scores = scores[kept]
    labels = labels[kept]
    if head.use_direction_classifier:
        direction_labels = dir_preds[anchors_mask][kept].argmax(axis=-1)
        boxes[..., 6] += paddle.where(
            (boxes[..., 6] > 0) ^ direction_labels.astype("bool"),
            paddle.to_tensor(math.pi),
            paddle.to_tensor(0.0),
        )

    # rotate_nms_pcdet receives z-centered boxes; SSDHead converts back after NMS.
    boxes[:, 2] = boxes[:, 2] + boxes[:, 5] * 0.5
    return {"boxes": boxes, "scores": scores, "labels": labels}


class CandidateCapture:
    """Capture candidates while retaining the original default postprocess result."""

    def __init__(self, head):
        self.head = head
        self.original = None
        self.current_batch = []

    def __enter__(self):
        self.original = self.head._single_post_process

        def wrapped(box_preds, cls_preds, iou_preds=None, dir_preds=None, anchors_mask=None):
            del iou_preds  # The production method currently does not use it for scoring.
            self.current_batch.append(
                prepare_candidates(self.head, box_preds, cls_preds, dir_preds, anchors_mask)
            )
            return self.original(
                box_preds,
                cls_preds,
                iou_preds=None,
                dir_preds=dir_preds,
                anchors_mask=anchors_mask,
            )

        self.head._single_post_process = wrapped
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.head._single_post_process = self.original

    def start_batch(self):
        self.current_batch = []

    def finish_batch(self, expected_count: int):
        captured = self.current_batch
        self.current_batch = []
        if len(captured) != expected_count:
            raise RuntimeError(
                "Could not capture one candidate list per evaluation sample: "
                f"captured={len(captured)}, expected={expected_count}"
            )
        return captured


def result_from_selection(head, candidates, selected):
    """Mirror SSDHead._box_not_empty after rotate_nms_pcdet returns indices."""
    import paddle

    if candidates["scores"].shape[0] == 0:
        return head._box_empty()
    boxes = paddle.index_select(candidates["boxes"], selected, axis=0)
    boxes[:, 2] = boxes[:, 2] - boxes[:, 5] * 0.5
    return {
        "box3d_lidar": boxes,
        "scores": paddle.index_select(candidates["scores"], selected, axis=0),
        "label_preds": paddle.index_select(candidates["labels"], selected, axis=0),
    }


def build_grid_predictions_for_sample(head, candidates, path, calibs, meta):
    """Use six NMS calls (IoU x pre_max); post_max only truncates selections."""
    from paddle3d.models.layers.layer_libs import rotate_nms_pcdet

    predictions = {}
    if candidates["scores"].shape[0] == 0:
        for setting in SETTINGS:
            predictions[setting] = head._parse_result_to_sample(head._box_empty(), path, calibs, meta)
        return predictions

    nms_selections = {}
    for iou_threshold in IOU_THRESHOLDS:
        for pre_max_size in PRE_MAX_SIZES:
            nms_selections[(iou_threshold, pre_max_size)] = rotate_nms_pcdet(
                candidates["boxes"],
                candidates["scores"],
                thresh=iou_threshold,
                pre_max_size=pre_max_size,
                post_max_size=None,
            )

    for setting in SETTINGS:
        iou_threshold, pre_max_size, post_max_size = setting
        selected = nms_selections[(iou_threshold, pre_max_size)][:post_max_size]
        result = result_from_selection(head, candidates, selected)
        predictions[setting] = head._parse_result_to_sample(result, path, calibs, meta)
    return predictions


def evaluate_checkpoint(run_dir: Path, output_dir: Path) -> tuple[list[dict], dict]:
    """Run the fixed checkpoint once and evaluate all predefined NMS settings."""
    import paddle
    from paddle.io import DataLoader

    sys.path.insert(0, "/recovery/src")
    from paddle3d.apis.config import Config
    from paddle3d.apis.pipeline import validation_step
    from paddle3d.datasets.kitti.kitti_metric import KittiMetric
    from paddle3d.thirdparty import kitti_eval
    from paddle3d.utils.checkpoint import load_pretrained_model

    protocol = protocol_from_run(run_dir)
    checkpoint = checkpoint_info(run_dir)
    resolved_config = run_dir / "resolved_config.yaml"
    cfg = Config(path=str(resolved_config), batch_size=EXPECTED_PROTOCOL["evaluation_batch_size"])
    head_config = cfg.dic["model"]["head"]
    for key, expected in (
        ("nms_score_threshold", EXPECTED_PROTOCOL["nms_score_threshold"]),
        ("nms_pre_max_size", EXPECTED_PROTOCOL["nms_pre_max_size"]),
        ("nms_post_max_size", EXPECTED_PROTOCOL["nms_post_max_size"]),
        ("nms_iou_threshold", EXPECTED_PROTOCOL["nms_iou_threshold"]),
    ):
        if head_config.get(key) != expected:
            raise RuntimeError(f"Resolved config mismatch: {key}={head_config.get(key)!r}")
    if cfg.dic["dataset"]["split_hash"] != SPLIT_HASH:
        raise RuntimeError("Resolved config split hash mismatch")

    def worker_init_fn(worker_id):
        np.random.seed(1024)

    if paddle.device.get_device().startswith("cpu") and paddle.is_compiled_with_cuda():
        paddle.set_device("gpu:0")
    model = cfg.model
    load_pretrained_model(model, str(checkpoint["path"]))
    metric_obj = cfg.val_dataset.metric
    if not isinstance(metric_obj, KittiMetric):
        raise RuntimeError(f"Unexpected validation metric: {type(metric_obj)}")
    loader = DataLoader(
        cfg.val_dataset,
        batch_size=EXPECTED_PROTOCOL["evaluation_batch_size"],
        shuffle=False,
        drop_last=False,
        num_workers=EXPECTED_PROTOCOL["evaluation_num_workers"],
        worker_init_fn=worker_init_fn,
        collate_fn=model.collate_fn,
    )

    original_predictions = []
    grid_predictions = {setting: [] for setting in SETTINGS}
    candidate_score_minimum = float("inf")
    started = time.time()
    model.eval()
    with CandidateCapture(model.head) as capture:
        for sample in loader:
            batch_size = len(sample["data"])
            capture.start_batch()
            canonical_predictions = validation_step(model, sample)
            candidates_per_sample = capture.finish_batch(batch_size)
            if len(canonical_predictions) != batch_size:
                raise RuntimeError("Canonical prediction batch size mismatch")
            original_predictions.extend(canonical_predictions)
            for index, candidates in enumerate(candidates_per_sample):
                if candidates["scores"].shape[0]:
                    candidate_score_minimum = min(candidate_score_minimum, float(candidates["scores"].min()))
                meta = {key: value[index] for key, value in sample["meta"].items()}
                sample_predictions = build_grid_predictions_for_sample(
                    model.head,
                    candidates,
                    sample["path"][index],
                    sample["calibs"][index],
                    meta,
                )
                for setting, prediction in sample_predictions.items():
                    grid_predictions[setting].append(prediction)

    if len(original_predictions) != len(cfg.val_dataset):
        raise RuntimeError("Canonical prediction count does not match validation set")
    if any(len(predictions) != len(cfg.val_dataset) for predictions in grid_predictions.values()):
        raise RuntimeError("Grid prediction count does not match validation set")
    if candidate_score_minimum < EXPECTED_PROTOCOL["nms_score_threshold"]:
        raise RuntimeError("Captured a candidate below the locked score threshold")

    gt_annos = metric_obj._parse_gt_to_eval_format(metric_obj.gt_annos)
    canonical_dt_annos = metric_obj._parse_predictions_to_eval_format(original_predictions)
    reference_dt_annos = metric_obj._parse_predictions_to_eval_format(grid_predictions[REFERENCE_SETTING])
    prediction_max_abs_error = annotation_max_abs_error(canonical_dt_annos, reference_dt_annos)
    if prediction_max_abs_error > 1e-6:
        raise RuntimeError(
            f"Captured default-NMS predictions differ from canonical output: {prediction_max_abs_error}"
        )

    canonical_result = kitti_eval(
        gt_annos,
        canonical_dt_annos,
        current_classes=["Car"],
        metric_types=["3d"],
        recall_type="R40",
    )
    canonical_ap = extract_car_3d_ap(canonical_result)
    finalized_metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))["metrics"]
    finalized_ap = (
        float(finalized_metrics["AP_R40_Easy"]),
        float(finalized_metrics["AP_R40_Moderate"]),
        float(finalized_metrics["AP_R40_Hard"]),
    )
    canonical_errors = {
        "easy_abs_error": abs(canonical_ap[0] - finalized_ap[0]),
        "moderate_abs_error": abs(canonical_ap[1] - finalized_ap[1]),
        "hard_abs_error": abs(canonical_ap[2] - finalized_ap[2]),
    }
    canonical_errors["matches_finalized_metrics"] = all(value <= 1e-6 for value in canonical_errors.values())
    if not canonical_errors["matches_finalized_metrics"]:
        raise RuntimeError(f"Canonical result does not reproduce finalized metrics: {canonical_errors}")

    rows = []
    reference_ap = None
    for setting in SETTINGS:
        dt_annos = metric_obj._parse_predictions_to_eval_format(grid_predictions[setting])
        result = kitti_eval(
            gt_annos,
            dt_annos,
            current_classes=["Car"],
            metric_types=["3d"],
            recall_type="R40",
        )
        ap_easy, ap_moderate, ap_hard = extract_car_3d_ap(result)
        if setting == REFERENCE_SETTING:
            reference_ap = (ap_easy, ap_moderate, ap_hard)
        row = {
            "experiment": run_dir.parent.name.split("_")[0],
            "experiment_id": run_dir.parent.name,
            "seed": int(run_dir.name.replace("seed", "")),
            "checkpoint_iteration": 299200,
            "checkpoint_sha256": checkpoint["sha256"],
            "score_threshold": EXPECTED_PROTOCOL["nms_score_threshold"],
            **setting_values(setting),
            "n_predictions": int(sum(len(anno["score"]) for anno in dt_annos)),
            "ap_r40_easy": ap_easy,
            "ap_r40_moderate": ap_moderate,
            "ap_r40_hard": ap_hard,
        }
        rows.append(row)

    if reference_ap is None:
        raise RuntimeError("Reference NMS setting was not evaluated")
    reference_errors = {
        "easy_abs_error": abs(reference_ap[0] - finalized_ap[0]),
        "moderate_abs_error": abs(reference_ap[1] - finalized_ap[1]),
        "hard_abs_error": abs(reference_ap[2] - finalized_ap[2]),
    }
    reference_errors["matches_finalized_metrics"] = all(value <= 1e-6 for value in reference_errors.values())
    if not reference_errors["matches_finalized_metrics"]:
        raise RuntimeError(f"Reference grid result does not reproduce finalized metrics: {reference_errors}")

    per_seed_dir = output_dir / "per_seed"
    per_seed_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{run_dir.parent.name}_{run_dir.name}"
    write_csv(per_seed_dir / f"{stem}.csv", rows)
    record = {
        "run_dir": str(run_dir),
        "checkpoint": checkpoint,
        "protocol": protocol,
        "resolved_config_sha256": sha256_file(resolved_config),
        "finalized_metrics": finalized_metrics,
        "canonical_reproduction_check": canonical_errors,
        "grid_reference_reproduction_check": reference_errors,
        "canonical_vs_grid_reference_prediction_max_abs_error": prediction_max_abs_error,
        "captured_candidate_score_minimum": candidate_score_minimum,
        "elapsed_seconds": time.time() - started,
    }
    write_json(per_seed_dir / f"{stem}_check.json", record)

    del loader, metric_obj, model, cfg
    gc.collect()
    if hasattr(paddle.device, "cuda") and hasattr(paddle.device.cuda, "empty_cache"):
        paddle.device.cuda.empty_cache()
    return rows, record


def aggregate_rows(rows: list[dict], output_dir: Path) -> dict:
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["experiment"], row["nms_iou_threshold"], row["nms_pre_max_size"], row["nms_post_max_size"])].append(row)

    means = []
    for (experiment, iou_threshold, pre_max_size, post_max_size), group in sorted(grouped.items()):
        summary = {
            "experiment": experiment,
            **setting_values((iou_threshold, pre_max_size, post_max_size)),
            "n_seeds": len(group),
        }
        for metric in ("easy", "moderate", "hard"):
            values = np.asarray([row[f"ap_r40_{metric}"] for row in group], dtype=float)
            summary[f"{metric}_mean"] = float(values.mean())
            summary[f"{metric}_sd"] = float(values.std(ddof=1))
        means.append(summary)

    by_key = {
        (row["experiment"], row["seed"], row["nms_iou_threshold"], row["nms_pre_max_size"], row["nms_post_max_size"]): row
        for row in rows
    }
    paired = []
    direction = []
    for setting in SETTINGS:
        iou_threshold, pre_max_size, post_max_size = setting
        setting_rows = []
        for seed in (0, 1, 2):
            e00 = by_key[("E00", seed, iou_threshold, pre_max_size, post_max_size)]
            e04 = by_key[("E04", seed, iou_threshold, pre_max_size, post_max_size)]
            delta = {
                "seed": seed,
                **setting_values(setting),
                "easy_delta_e04_minus_e00": e04["ap_r40_easy"] - e00["ap_r40_easy"],
                "moderate_delta_e04_minus_e00": e04["ap_r40_moderate"] - e00["ap_r40_moderate"],
                "hard_delta_e04_minus_e00": e04["ap_r40_hard"] - e00["ap_r40_hard"],
            }
            paired.append(delta)
            setting_rows.append(delta)
        summary = {**setting_values(setting)}
        for metric in ("easy", "moderate", "hard"):
            values = np.asarray([row[f"{metric}_delta_e04_minus_e00"] for row in setting_rows], dtype=float)
            summary[f"{metric}_delta_mean"] = float(values.mean())
            summary[f"{metric}_delta_sd"] = float(values.std(ddof=1))
            summary[f"{metric}_positive_seed_count"] = int(np.sum(values > 0.0))
            summary[f"{metric}_all_seeds_positive"] = bool(np.all(values > 0.0))
            summary[f"{metric}_all_seeds_negative"] = bool(np.all(values < 0.0))
        summary["all_metrics_all_seeds_positive"] = bool(
            all(summary[f"{metric}_all_seeds_positive"] for metric in ("easy", "moderate", "hard"))
        )
        direction.append(summary)

    sensitivity_rows = []
    for experiment in ("E00", "E04"):
        for seed in (0, 1, 2):
            sample_rows = [row for row in rows if row["experiment"] == experiment and row["seed"] == seed]
            reference = by_key[(experiment, seed, *REFERENCE_SETTING)]
            for metric in ("easy", "moderate", "hard"):
                values = np.asarray([row[f"ap_r40_{metric}"] for row in sample_rows], dtype=float)
                sensitivity_rows.append({
                    "experiment": experiment,
                    "seed": seed,
                    "metric": metric,
                    "ap_range_across_grid": float(values.max() - values.min()),
                    "max_abs_change_from_reference": float(np.max(np.abs(values - reference[f"ap_r40_{metric}"]))),
                    "reference_ap": float(reference[f"ap_r40_{metric}"]),
                })

    sensitivity_summary = []
    for experiment in ("E00", "E04"):
        for metric in ("easy", "moderate", "hard"):
            group = [row for row in sensitivity_rows if row["experiment"] == experiment and row["metric"] == metric]
            ranges = np.asarray([row["ap_range_across_grid"] for row in group], dtype=float)
            changes = np.asarray([row["max_abs_change_from_reference"] for row in group], dtype=float)
            sensitivity_summary.append({
                "experiment": experiment,
                "metric": metric,
                "range_mean": float(ranges.mean()),
                "range_sd": float(ranges.std(ddof=1)),
                "max_abs_change_mean": float(changes.mean()),
                "max_abs_change_sd": float(changes.std(ddof=1)),
            })

    paired_sensitivity = []
    for metric in ("easy", "moderate", "hard"):
        for seed in (0, 1, 2):
            e00 = next(row for row in sensitivity_rows if row["experiment"] == "E00" and row["seed"] == seed and row["metric"] == metric)
            e04 = next(row for row in sensitivity_rows if row["experiment"] == "E04" and row["seed"] == seed and row["metric"] == metric)
            paired_sensitivity.append({
                "metric": metric,
                "seed": seed,
                "range_delta_e04_minus_e00": e04["ap_range_across_grid"] - e00["ap_range_across_grid"],
                "max_abs_change_delta_e04_minus_e00": e04["max_abs_change_from_reference"] - e00["max_abs_change_from_reference"],
            })

    sensitivity_assessment = {}
    for metric in ("easy", "moderate", "hard"):
        group = [row for row in paired_sensitivity if row["metric"] == metric]
        range_deltas = np.asarray([row["range_delta_e04_minus_e00"] for row in group], dtype=float)
        change_deltas = np.asarray([row["max_abs_change_delta_e04_minus_e00"] for row in group], dtype=float)
        sensitivity_assessment[metric] = {
            "range_delta_mean": float(range_deltas.mean()),
            "range_delta_sd": float(range_deltas.std(ddof=1)),
            "range_delta_positive_seed_count": int(np.sum(range_deltas > 0.0)),
            "e04_range_larger_for_all_three_seeds": bool(np.all(range_deltas > 0.0)),
            "max_abs_change_delta_mean": float(change_deltas.mean()),
            "max_abs_change_delta_sd": float(change_deltas.std(ddof=1)),
        }

    write_csv(output_dir / "mean_sd_across_seeds.csv", means)
    write_csv(output_dir / "paired_seed_differences.csv", paired)
    write_csv(output_dir / "e04_minus_e00_summary.csv", direction)
    write_csv(output_dir / "per_seed_sensitivity.csv", sensitivity_rows)
    write_csv(output_dir / "sensitivity_summary.csv", sensitivity_summary)
    write_csv(output_dir / "paired_sensitivity.csv", paired_sensitivity)
    write_json(output_dir / "sensitivity_assessment.json", sensitivity_assessment)
    return {
        "mean_sd": means,
        "paired_seed_differences": paired,
        "direction_summary": direction,
        "sensitivity_summary": sensitivity_summary,
        "paired_sensitivity": paired_sensitivity,
        "sensitivity_assessment": sensitivity_assessment,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recovery-root", type=Path, default="/recovery")
    parser.add_argument("--output-dir", type=Path, default="/analysis")
    parser.add_argument("--only", choices=("all", "E00_seed0"), default="all")
    args = parser.parse_args()
    recovery_root = args.recovery_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    run_records = []
    requested = [(short, experiment_id, seed) for short, (experiment_id, seeds) in EXPERIMENTS.items() for seed in seeds]
    if args.only == "E00_seed0":
        requested = [item for item in requested if item[0] == "E00" and item[2] == 0]
    for short_name, experiment_id, seed in requested:
        run_dir = recovery_root / "runs" / experiment_id / f"seed{seed}"
        rows, record = evaluate_checkpoint(run_dir, output_dir)
        all_rows.extend(rows)
        run_records.append({"experiment": short_name, "experiment_id": experiment_id, "seed": seed, **record})

    write_csv(output_dir / "all_nms_results.csv", all_rows)
    if args.only != "all":
        write_json(output_dir / "smoke_result.json", {"runs": run_records, "rows": len(all_rows)})
        print(json.dumps({"status": "smoke_ok", "rows": len(all_rows), "output_dir": str(output_dir)}, sort_keys=True))
        return

    derived = aggregate_rows(all_rows, output_dir)
    immutable_inputs = []
    for _, (experiment_id, seeds) in EXPERIMENTS.items():
        for seed in seeds:
            run_dir = recovery_root / "runs" / experiment_id / f"seed{seed}"
            for relative_path in (
                "resolved_config.yaml",
                "evaluation_protocol.json",
                "experiment_manifest.json",
                "metrics.json",
                "checkpoints/iter_299200/model.pdparams",
            ):
                path = run_dir / relative_path
                immutable_inputs.append({
                    "path": str(path),
                    "sha256": sha256_file(path),
                    "bytes": path.stat().st_size,
                })
    validation_split = recovery_root / "data" / "KITTI" / "ImageSets" / "val.txt"
    provenance = {
        "analysis": "read_only_nms_sensitivity",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_script_sha256": sha256_file(Path(__file__).resolve()),
        "container_image": os.environ.get("DRA_RUNTIME_IMAGE", "unrecorded"),
        "container_image_id": os.environ.get("DRA_RUNTIME_IMAGE_ID", "unrecorded"),
        "source_root": str(recovery_root / "src"),
        "dataset_root": str(recovery_root / "data" / "KITTI"),
        "mounted_validation_split": {
            "path": str(validation_split),
            "count": len(validation_split.read_text(encoding="utf-8").splitlines()),
            "sha256": sha256_file(validation_split),
        },
        "split_hash": SPLIT_HASH,
        "fixed_score_threshold": EXPECTED_PROTOCOL["nms_score_threshold"],
        "fixed_metric": "Car 3D AP_R40 at IoU 0.7",
        "fixed_evaluation_settings": EXPECTED_PROTOCOL,
        "nms_grid": [setting_values(setting) for setting in SETTINGS],
        "reference_nms_setting": setting_values(REFERENCE_SETTING),
        "nms_method": "Captured post-score-filter/pre-NMS candidates and reapplied repository rotate_nms_pcdet; default grid point must reproduce canonical and finalized output.",
        "sensitivity_rule": "Report E04 as consistently more NMS-sensitive only if its AP range is larger than E00 for all three paired seeds for a metric; no model-specific NMS setting is selected.",
        "runs": run_records,
        "immutable_input_hashes": immutable_inputs,
        "artifacts": sorted(str(path.relative_to(output_dir)) for path in output_dir.rglob("*") if path.is_file()),
    }
    write_json(output_dir / "provenance.json", provenance)
    write_json(output_dir / "summary.json", {
        "nms_grid": [setting_values(setting) for setting in SETTINGS],
        "reference_nms_setting": setting_values(REFERENCE_SETTING),
        **derived,
    })
    print(json.dumps({"status": "ok", "rows": len(all_rows), "output_dir": str(output_dir)}, sort_keys=True))


if __name__ == "__main__":
    main()
