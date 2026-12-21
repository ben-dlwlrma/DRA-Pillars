"""Small, dependency-free run provenance helpers for confirmatory experiments."""

import copy
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import yaml


# Keep run outputs and archived inputs outside the source hash.  The recovery
# workspace has a stable root, while this module lives below ``src``.
RECOVERY_ROOT = Path(__file__).resolve().parents[3]
SOURCE_ROOT = RECOVERY_ROOT / "src"
REQUIRED_ARCHITECTURE = (
    "activation",
    "use_daca",
    "use_agff",
    "use_ra_loss",
    "head_type",
)


def _deep_merge(base, overlay):
    result = copy.deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _load_yaml(path):
    path = Path(path).resolve()
    with path.open("r", encoding="utf-8") as handle:
        current = yaml.safe_load(handle) or {}
    base_name = current.pop("_base_", None)
    if not base_name:
        return current
    base_path = (path.parent / base_name).resolve()
    if not base_path.exists():
        raise FileNotFoundError("Base configuration does not exist: {}".format(base_path))
    return _deep_merge(_load_yaml(base_path), current)


def _resolve_project_path(value):
    path = Path(os.path.expandvars(str(value)))
    if path.is_absolute():
        return path
    candidates = (
        Path.cwd() / path,
        SOURCE_ROOT / path,
        RECOVERY_ROOT / path,
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return (Path.cwd() / path).resolve()


def _split_hash(split_files):
    digest = hashlib.sha256()
    for name in sorted(split_files):
        raw_path = split_files[name]
        path = _resolve_project_path(raw_path)
        if not path.exists():
            raise FileNotFoundError("Split file does not exist: {}".format(path))
        digest.update(name.encode("utf-8"))
        digest.update(b"\n")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _canonical(value):
    if isinstance(value, dict):
        return {key: _canonical(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [_canonical(item) for item in value]
    if isinstance(value, tuple):
        return [_canonical(item) for item in value]
    if isinstance(value, str):
        return value.replace("\\", "/")
    return value


def canonical_json(config):
    return json.dumps(_canonical(config), ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def sha256_bytes(payload):
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_manifest():
    files = []
    for path in sorted(SOURCE_ROOT.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        relative = path.relative_to(SOURCE_ROOT).as_posix()
        files.append({"path": relative, "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    digest = sha256_bytes(canonical_json(files).encode("utf-8"))
    return digest, files


def environment_manifest():
    info = {
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cwd": str(Path.cwd()),
    }
    try:
        import paddle

        info.update({
            "paddle": getattr(paddle, "__version__", None),
            "paddle_cuda": paddle.version.cuda(),
            "paddle_compiled_with_cuda": paddle.is_compiled_with_cuda(),
            "paddle_device": paddle.get_device(),
        })
    except Exception as exc:  # pragma: no cover - recorded for diagnostics
        info["paddle_error"] = repr(exc)
    try:
        info["git_commit"] = subprocess.check_output(
            ["git", "-C", str(SOURCE_ROOT), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        info["git_commit"] = None
    return info


def resolve_config(config_path, output_dir, seed=None):
    """Resolve one experiment spec and write all run-start provenance files."""
    config_path = Path(config_path).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    config = _load_yaml(config_path)
    if not config.get("experiment_id"):
        raise ValueError("experiment_id is required")
    if "ablation_opts" in config:
        raise ValueError("ablation_opts is forbidden; use the architecture block as the single source of truth")

    architecture = config.get("architecture") or {}
    missing = [key for key in REQUIRED_ARCHITECTURE if key not in architecture]
    if missing:
        raise ValueError("Missing architecture fields: {}".format(", ".join(missing)))
    if architecture["activation"] not in ("mish", "relu"):
        raise ValueError("architecture.activation must be 'mish' or 'relu'")
    if architecture["head_type"] not in ("standard", "iou_decoupled"):
        raise ValueError("architecture.head_type must be 'standard' or 'iou_decoupled'")

    dataset = config.get("dataset") or {}
    if not dataset.get("split_identifier"):
        raise ValueError("dataset.split_identifier is required")
    split_files = dataset.get("split_files") or {}
    if set(split_files) != {"train", "val"}:
        raise ValueError("dataset.split_files must contain exactly train and val")
    actual_split_hash = _split_hash(split_files)
    expected_split_hash = str(dataset.get("split_hash", "")).lower()
    if expected_split_hash and expected_split_hash != actual_split_hash:
        raise ValueError("dataset.split_hash mismatch: expected {}, found {}".format(expected_split_hash, actual_split_hash))
    dataset["split_hash"] = actual_split_hash
    config["dataset"] = dataset
    protocol = config.get("protocol") or {}
    required_protocol = ("metric", "threshold", "checkpoint_policy")
    missing_protocol = [key for key in required_protocol if key not in protocol]
    if missing_protocol:
        raise ValueError("Missing protocol fields: {}".format(", ".join(missing_protocol)))
    config["protocol"] = protocol
    config["seed"] = config.get("seed") if seed is None else seed

    model = config.get("model") or {}
    model.setdefault("pillar_encoder", {})["activation"] = architecture["activation"]
    model.setdefault("backbone", {})["activation"] = architecture["activation"]
    model.setdefault("backbone", {})["use_daca"] = bool(architecture["use_daca"])
    model.setdefault("neck", {})["activation"] = architecture["activation"]
    model.setdefault("neck", {})["use_agff"] = bool(architecture["use_agff"])
    model.setdefault("head", {})["activation"] = architecture["activation"]
    model.setdefault("head", {})["use_decoupled_head"] = architecture["head_type"] == "iou_decoupled"
    model.setdefault("loss", {})["use_ra_loss"] = bool(architecture["use_ra_loss"])
    # The semantic architecture block is authoritative; the nested values are
    # the resolved constructor arguments consumed by Paddle3D.
    config["model"] = model

    resolved_path = output_dir / "resolved_config.yaml"
    with resolved_path.open("w", encoding="utf-8", newline="\n") as handle:
        yaml.safe_dump(config, handle, sort_keys=False, allow_unicode=False)
    config_hash = sha256_bytes(canonical_json(config).encode("utf-8"))
    (output_dir / "config.canonical.json").write_text(canonical_json(config) + "\n", encoding="utf-8")
    (output_dir / "config_hash.txt").write_text(config_hash + "\n", encoding="utf-8")

    source_hash, files = source_manifest()
    (output_dir / "source_manifest.json").write_text(json.dumps(files, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "experiment_id": config.get("experiment_id"),
        "seed": config.get("seed"),
        "resolved_config": str(resolved_path),
        "config_hash": config_hash,
        "source_hash": source_hash,
        "dataset_split_hash": actual_split_hash,
        "environment": environment_manifest(),
        "command_line": sys.argv,
        "evaluation_protocol": config.get("protocol", {}),
        "checkpoints": [],
    }
    (output_dir / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return resolved_path, manifest


def finalize_training_manifest(output_dir):
    output_dir = Path(output_dir).resolve()
    manifest_path = output_dir / "experiment_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    checkpoints = []
    for path in sorted(output_dir.rglob("model.pdparams")):
        checkpoints.append({
            "path": str(path),
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        })
    manifest["checkpoints"] = checkpoints
    (output_dir / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (output_dir / "checkpoint_manifest.json").write_text(json.dumps(checkpoints, indent=2) + "\n", encoding="utf-8")
    return checkpoints


def build_metrics(config, manifest, checkpoint_path, metric_values, evaluation_settings):
    return {
        "experiment_id": config.get("experiment_id"),
        "seed": config.get("seed"),
        "config_hash": manifest.get("config_hash"),
        "source_hash": manifest.get("source_hash"),
        "dataset_split_hash": manifest.get("dataset_split_hash"),
        "checkpoint_path": str(Path(checkpoint_path).resolve()),
        "checkpoint_hash": sha256_file(checkpoint_path),
        "metrics": {
            "AP_R40_Easy": float(metric_values[0]),
            "AP_R40_Moderate": float(metric_values[1]),
            "AP_R40_Hard": float(metric_values[2]),
        },
        "evaluation_settings": evaluation_settings,
    }
