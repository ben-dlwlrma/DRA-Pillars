"""Install the recorded split lists and create a fit/tuning-only pilot view."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    "confirmatory": "5101a9c62928385f577042fefa6585a725e3567f482309d713b451bdfddb289b",
    "pilot": "1b616c4b56ee6705ee69347602d70522431c689480cf874225ce10b90ccc313f",
}
PAYLOAD = {"velodyne": ".bin", "label_2": ".txt", "calib": ".txt", "image_2": ".png"}


def install_split(dataset, kind):
    split = ROOT / "splits" / kind
    digest = hashlib.sha256()
    ids = []
    for name in ("train", "val"):
        data = (split / (name + ".txt")).read_bytes()
        digest.update(name.encode() + b"\n" + data)
        ids += data.decode("ascii").splitlines()
    if digest.hexdigest() != EXPECTED[kind] or len(ids) != len(set(ids)):
        raise ValueError("Frozen split integrity failure")
    target = dataset / "ImageSets"
    for name in ("train.txt", "val.txt"):
        destination = target / name
        if destination.exists() and destination.read_bytes() != (split / name).read_bytes():
            raise FileExistsError("Conflicting existing split: " + str(destination))
    target.mkdir(parents=True, exist_ok=True)
    for name in ("train.txt", "val.txt"):
        if not (target / name).exists():
            shutil.copyfile(split / name, target / name)
    return ids


def check_payload(dataset, ids):
    for category, suffix in PAYLOAD.items():
        missing = [i for i in ids if not (dataset / "training" / category / (i + suffix)).is_file()]
        allowed = {"005174"} if category == "image_2" else set()
        if set(missing) - allowed:
            raise FileNotFoundError("{} missing: {}".format(category, missing[:10]))
    if (dataset / "training/image_2/005174.png").exists() and "005174" in ids:
        raise ValueError("Historical frame 005174 used the image-size fallback; use --source to build the filtered dataset view.")
    print("Verified required payload for", len(ids), "frames.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--source", type=Path, help="Official KITTI extraction; create a new hard-linked historical dataset view")
    parser.add_argument("--pilot-root", type=Path, help="New, empty pilot dataset on the same filesystem")
    args = parser.parse_args()
    source = args.dataset.resolve()
    if args.source:
        if source.exists():
            raise FileExistsError(source)
        official = args.source.resolve()
        selected = []
        for name in ("train.txt", "val.txt"):
            selected.extend((ROOT / "splits/confirmatory" / name).read_text().splitlines())
        for category, suffix in PAYLOAD.items():
            target = source / "training" / category
            target.mkdir(parents=True)
            for i in sorted(selected):
                if category == "image_2" and i == "005174":
                    continue
                filename = i + suffix
                os.link(official / "training" / category / filename, target / filename)
    ids = install_split(source, "confirmatory")
    check_payload(source, ids)
    if args.pilot_root:
        dest = args.pilot_root.resolve()
        if dest.exists():
            raise FileExistsError(dest)
        fit = (ROOT / "splits/pilot/train.txt").read_text().splitlines()
        tune = (ROOT / "splits/pilot/val.txt").read_text().splitlines()
        train = (ROOT / "splits/confirmatory/train.txt").read_text().splitlines()
        if set(fit) & set(tune) or set(fit + tune) != set(train):
            raise ValueError("Pilot split must partition the confirmatory training set")
        for category, suffix in PAYLOAD.items():
            target = dest / "training" / category
            target.mkdir(parents=True, exist_ok=True)
            for i in sorted(fit + tune):
                if category == "image_2" and i == "005174":
                    continue
                filename = i + suffix
                os.link(source / "training" / category / filename, target / filename)
        install_split(dest, "pilot")
        check_payload(dest, fit + tune)
        print("Pilot fit/tuning view created. Generate its own fit-only database.")


if __name__ == "__main__":
    main()
