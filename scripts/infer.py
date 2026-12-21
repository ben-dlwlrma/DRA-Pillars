"""Inspect one validation frame with the same model and preprocessing as evaluation."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--frame", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    config, checkpoint, output = (p.resolve() for p in (args.config, args.model, args.output))
    os.chdir(str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "src"))
    import paddle
    from paddle3d.apis.config import Config
    from paddle3d.apis.pipeline import validation_step
    from paddle3d.utils.checkpoint import load_pretrained_model
    paddle.set_device("gpu:0")
    cfg = Config(path=str(config))
    model = cfg.model
    load_pretrained_model(model, str(checkpoint))
    dataset = cfg.val_dataset
    idx = dataset.data.index(args.frame)
    class SingleFrame(paddle.io.Dataset):
        def __len__(self):
            return 1

        def __getitem__(self, index):
            return dataset[idx]

    loader = paddle.io.DataLoader(SingleFrame(), batch_size=1, shuffle=False,
                                  num_workers=0, collate_fn=model.collate_fn)
    result = validation_step(model, next(iter(loader)))[0]
    def values(value):
        return [] if value is None else value.tolist()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        json.dump({"frame": args.frame, "boxes_3d": values(result.bboxes_3d),
                   "labels": values(result.labels), "scores": values(result.get("confidences"))}, f, indent=2)


if __name__ == "__main__":
    main()
