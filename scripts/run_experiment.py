"""Run a single locked paper configuration and evaluate its final checkpoint."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def run(*args):
    env = dict(os.environ, PYTHONPATH=str(SRC))
    subprocess.run([sys.executable, "-u", *map(str, args)], cwd=str(SRC), env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=["E0" + str(i) for i in range(6)] + ["C" + str(i) for i in range(4)])
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    pilot = args.experiment.startswith("C")
    if args.seed not in ((0, 1) if pilot else (0, 1, 2)):
        parser.error("Seed outside the paper protocol")
    kind = "pilot" if pilot else "confirmatory"
    config, = (SRC / "configs" / kind).glob(args.experiment + "*.yml")
    run_dir = ROOT / ("pilot_runs" if pilot else "runs") / config.stem / ("seed" + str(args.seed))
    if run_dir.exists():
        raise FileExistsError("Run directory already exists: " + str(run_dir))
    checkpoint_dir = run_dir / "checkpoints"
    iteration = 95720 if pilot else 299200
    train_args = ["tools/train.py", "--config", config, "--save_dir", checkpoint_dir,
                  "--seed", args.seed, "--num_workers", 2]
    if pilot:
        train_args += ["--save_interval", iteration]
    run(*train_args)
    checkpoint = checkpoint_dir / ("iter_" + str(iteration)) / "model.pdparams"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    for name in ("resolved_config.yaml", "config.canonical.json", "config_hash.txt",
                 "source_manifest.json", "experiment_manifest.json"):
        shutil.copyfile(checkpoint_dir / name, run_dir / name)
    manifest_path = run_dir / "experiment_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for item in manifest["checkpoints"]:
        if Path(item["path"]) == checkpoint:
            item.update(role="final_model", iteration=iteration)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    if not pilot:
        shutil.copyfile(ROOT / "protocol/evaluation_protocol.json", run_dir / "evaluation_protocol.json")
    run("tools/evaluate.py", "--config", run_dir / "resolved_config.yaml", "--model", checkpoint,
        "--run_dir", run_dir, "--num_workers", 2)
    print("Final metrics:", run_dir / "metrics.json")


if __name__ == "__main__":
    main()
