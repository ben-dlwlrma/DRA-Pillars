# DRA-Pillars

Research code and seed-level results for **DRA-Pillars: a controlled study of density- and range-motivated design choices for pillar-based LiDAR 3D detection**, Jing Sun and Jianan Lin, *Journal of Electronic Imaging*, 35(6), 063007 (2026). [Published paper](https://doi.org/10.1117/1.JEI.35.6.063007).

The paper evaluates four design components in a controlled pillar-based detector on KITTI Car. All confirmatory configurations use the same split, three paired seeds, training budget, final checkpoint, score threshold and NMS. The conditional effects are heterogeneous. E05 has the highest observed mean across the three difficulty levels, and the RA-by-head interaction remains inconclusive.

## Confirmatory configurations and results

Car 3D AP_R40 at 3D IoU 0.7, mean ± sample SD across seeds 0, 1, 2 (paper Table 6).

| Config | DACA | AGFF | RA | Decoupled | Easy | Moderate | Hard |
|---|---|---|---|---|---:|---:|---:|
| E00 | Off | Off | Off | Off | 95.004 ± 0.290 | 84.582 ± 0.299 | 81.093 ± 0.516 |
| E01 | On | Off | Off | Off | 94.667 ± 0.553 | 84.215 ± 0.714 | 81.063 ± 0.466 |
| E02 | On | On | Off | Off | 95.164 ± 0.465 | 84.856 ± 0.668 | 81.718 ± 1.232 |
| E03 | On | On | On | Off | 93.716 ± 1.939 | 82.808 ± 2.702 | 79.580 ± 2.810 |
| E04 | On | On | On | On | 94.591 ± 0.308 | 83.938 ± 1.108 | 80.408 ± 0.870 |
| E05 | On | On | Off | On | 95.577 ± 0.202 | 85.689 ± 0.740 | 82.877 ± 0.921 |

All configurations use Mish. Training uses Adam (initial LR 0.0002, weight decay 0.0001, global gradient clipping 10, batch size 2, 299,200 iterations), StepDecay 0.8 every 44,880 iterations, and the augmentation and anchor settings in `src/configs/confirmatory/`. The explicit final checkpoint is evaluated with score 0.05, rotated BEV NMS IoU 0.5, pre-NMS 1000, post-NMS 300, evaluation batch size 2 and two workers. RA OFF uses the effective standard regression loss. The decoupled head includes auxiliary IoU supervision; inference uses the classification score.

The standalone distribution omits the unrelated Apollo/BEV-LaneDet lane-detection implementation and its registration imports because upstream licensing could not be confirmed. The PointPillars model, loss, KITTI processing, protocol configurations and research results are preserved.

## Environment

The study used one GPU (typically RTX 4060 Laptop GPU), Python 3.10.13, PaddlePaddle 2.6.1 with CUDA 12.0. The runtime manifests list cuDNN 8.9.1 while logs report runtime cuDNN 8.8 with a compile-against-8.9 warning. The recorded custom runtime image was `dra-exp-e00-runtime:20260808` (image ID `sha256:7593ed6f616bd518f5a30b2908cbd019a2e9aa11126966f45973ef3867fc33fd`), derived from the [PaddlePaddle 2.6.1 CUDA 12 base](https://hub.docker.com/layers/paddlepaddle/paddle/2.6.1-gpu-cuda12.0-cudnn8.9-trt8.6/images/sha256-da6837f897e91bfa4d11c021787266b3b4b5ed26bf403b79c1204cc418adf08d).

Use Linux with NVIDIA Container Toolkit, a compatible NVIDIA driver, Docker, and sufficient GPU memory. The Dockerfile uses the digest-pinned historical public base image (Linux amd64), with the exact additional or changed package versions recovered from the recorded runtime image. OR-Tools 9.3.10497 is no longer listed on PyPI; the requirements file uses its original [official Linux CPython 3.10 wheel](https://github.com/google/or-tools/releases/tag/v9.3) with a verified SHA-256. The public-base image was successfully built using an existing pip download cache. Voxelization and NMS require a CUDA development toolchain and compile custom extensions on first use. A bounded smoke test completed one batch-size-two training update and inference/evaluation over 50 validation frames; this run is solely a functionality check and does not contribute to the reported AP.

From the repository root:

```bash
docker build -t dra-pillars:jei .
docker run --rm --gpus all --shm-size=8g dra-pillars:jei python -c "import paddle, paddle3d; print(paddle.__version__, paddle.version.cuda()); paddle.utils.run_check()"
```

## Data preparation

Open the [official KITTI object detection download page](https://www.cvlibs.net/datasets/kitti/eval_object.php). The download entries currently require a KITTI account. Follow the [official registration and download policy](https://www.cvlibs.net/datasets/kitti/user_login.php), including the stated purpose of use and institutional email. Download the following four components and extract each archive into the same raw dataset directory. Keep the archive directory structure (e.g., `raw_kitti/training/velodyne/000000.bin`). The official package sizes include training and test data; the paper uses only the training partition.

| Official component | Listed download size | Training extraction path |
|---|---:|---|
| Velodyne point clouds | 29 GB | `training/velodyne/*.bin` |
| Camera calibration matrices | 16 MB | `training/calib/*.txt` |
| Training labels | 5 MB | `training/label_2/*.txt` |
| Left color images | 12 GB | `training/image_2/*.png` |

The official object development kit is optional for inspecting the dataset format. Right images, temporal image sequences and test-set submissions are unnecessary for this study. Images provide the actual dimensions for camera-frustum filtering. KITTI's data terms are [CC BY-NC-SA 3.0](https://www.cvlibs.net/datasets/kitti/); obtain the payload from KITTI and follow its attribution, noncommercial and share-alike terms. Cite Geiger, Lenz and Urtasun, *Are we ready for autonomous driving? The KITTI vision benchmark suite*, CVPR 2012.

The paper uses a frozen 80/20 split of 7,480 available frames (5,984 train, 1,496 validation). The original split was generated from sorted LiDAR IDs shuffled with Python seed 42. Frame `005231` had a label but no LiDAR in the historical payload and is excluded. The historical `005174` left image was absent, so its camera-frustum calculation uses the existing 375 × 1242 fallback. To replicate this, the preparation command creates a hard-linked historical view and leaves the official extraction intact. Store the raw extraction and view on the same filesystem. Exact split lists and LF bytes are provided in `splits/`.

```text
DRA-Pillars/
├── raw_kitti/                     # official extraction; keep outside Git
│   └── training/
│       ├── velodyne/              # .bin
│       ├── calib/                 # .txt
│       ├── label_2/               # .txt
│       └── image_2/               # .png
├── data/
│   ├── KITTI/
│   │   ├── ImageSets/{train,val}.txt
│   │   ├── training/{velodyne,calib,label_2,image_2}/
│   │   └── kitti_train_gt_database/
│   │       ├── anno_info_train.pkl
│   │       ├── Car/
│   │       ├── Cyclist/
│   │       └── Pedestrian/
│   └── KITTI_pilot/               # optional fit-only preparation
├── splits/{confirmatory,pilot}/
├── src/
└── runs/
```

Prepare the historical view on the host with Python 3.10:

```bash
python scripts/prepare_data.py --source raw_kitti --dataset data/KITTI
```

If you already have the historical payload at `data/KITTI`, use `python scripts/prepare_data.py --dataset data/KITTI` to verify it and install the frozen lists. It refuses conflicting split files. The confirmatory split hash is `5101a9c62928385f577042fefa6585a725e3567f482309d713b451bdfddb289b` (SHA-256 of split name, LF, and raw list bytes, in train/val order).

Generate the training-only database once in a fresh dataset view:

```bash
docker run --rm --gpus all --shm-size=8g -v "$PWD:/recovery" -w /recovery/src dra-pillars:jei \
  python tools/create_det_gt_database.py --dataset_name kitti --dataset_root ../data/KITTI --save_dir ../data/KITTI
```

The recorded annotation pickle SHA-256 was `e4f216d411fd7bbb468528ec91085ab2f5e266801bff339fe26a5605adadf826`. Regenerated serialization can differ by library/runtime; use the locked split and preserve the generated database with your run provenance. Raw data, GT crops, checkpoints, and generated outputs should remain locally available. The release includes the split lists and aggregated measurements, with KITTI assets obtained independently.

## Training and evaluation

Run one training/evaluation pair with the locked configuration:

```bash
docker run --rm --gpus all --shm-size=8g -v "$PWD:/recovery" -w /recovery/src dra-pillars:jei \
  python ../scripts/run_experiment.py E04 --seed 0
```

Repeat with E00–E05 and seeds 0, 1, 2 (18 runs). A run writes its resolved YAML, source/config hashes, checkpoint manifest and metrics under `runs/<experiment_id>/seed<seed>/`. Training uses the recorded final checkpoint at `checkpoints/iter_299200/model.pdparams`. The wrapper refuses an existing run directory. For manual evaluation of one trained run:

```bash
docker run --rm --gpus all --shm-size=8g -v "$PWD:/recovery" -w /recovery/src dra-pillars:jei \
 python tools/evaluate.py \
 --config ../runs/E04_full_daca_agff_ra_decoupled/seed0/resolved_config.yaml \
 --model ../runs/E04_full_daca_agff_ra_decoupled/seed0/checkpoints/iter_299200/model.pdparams \
 --run_dir ../runs/E04_full_daca_agff_ra_decoupled/seed0 --num_workers 2
```

Inspect one frame from the validation list using the same preprocessing and checkpoint:

```bash
FRAME=$(head -1 splits/confirmatory/val.txt)
docker run --rm --gpus all --shm-size=8g -v "$PWD:/recovery" -w /recovery/src dra-pillars:jei \
 python ../scripts/infer.py --config ../runs/E04_full_daca_agff_ra_decoupled/seed0/resolved_config.yaml \
 --model ../runs/E04_full_daca_agff_ra_decoupled/seed0/checkpoints/iter_299200/model.pdparams \
 --frame "$FRAME" --output ../generated/frame.json
```

The exported inference tool is also retained at `src/tools/export.py`. The single-frame wrapper uses the same checkpoint and validation transformations.

## Sensitivity and pilot

Reproduce the paper's threshold and NMS sweeps with the six E00/E04 final checkpoints and their run records:

```bash
docker run --rm --gpus all --shm-size=8g -v "$PWD:/recovery" -w /recovery/src dra-pillars:jei \
 python ../scripts/run_threshold_sensitivity.py --output-dir /recovery/generated/threshold

docker run --rm --gpus all --shm-size=8g -v "$PWD:/recovery" -w /recovery/src dra-pillars:jei \
 python ../scripts/run_nms_sensitivity.py --output-dir /recovery/generated/nms
```

The grid is fixed by the paper. The score sweep uses post-NMS filtering with the pre-NMS score floor at 0.05. The NMS analysis applies the predefined 3 × 2 × 2 grid at the fixed score threshold.

The RA-fidelity pilot is a distinct two-seed calibration (C0–C3, seeds 0/1, 95,720 iterations). Its fit/tuning lists contain 4,787 and 1,197 frames drawn solely from the confirmatory training split, and exclude all confirmatory validation frames. The pilot split hash is `1b616c4b56ee6705ee69347602d70522431c689480cf874225ce10b90ccc313f`. Build its filtered dataset view and fit-only sampling database before pilot runs. Mount the pilot view at the same in-container path required by the frozen configs.

```bash
python scripts/prepare_data.py --dataset data/KITTI --pilot-root data/KITTI_pilot
docker run --rm --gpus all --shm-size=8g -v "$PWD:/recovery" \
 -v "$PWD/data/KITTI_pilot:/recovery/data/KITTI" -w /recovery/src dra-pillars:jei \
 python tools/create_det_gt_database.py --dataset_name kitti --dataset_root ../data/KITTI --save_dir ../data/KITTI

docker run --rm --gpus all --shm-size=8g -v "$PWD:/recovery" \
 -v "$PWD/data/KITTI_pilot:/recovery/data/KITTI" -w /recovery/src dra-pillars:jei \
 python ../scripts/run_experiment.py C0 --seed 0
```

Pilot outputs are written to `pilot_runs/`. The archived pilot seed records reproduce the paper's inconclusive decision. The full pilot training schedule has not been rerun.

## Reproduce paper tables without GPU

```bash
python scripts/aggregate_results.py
```

For newly trained runs, pass `--runs runs --pilot-runs pilot_runs --threshold-csv generated/threshold/all_threshold_results.csv --nms-csv generated/nms/all_nms_results.csv`. Omitting an input option selects the archived paper results for that analysis.

The default uses the four supplied full-precision seed-level CSV files, reproducing Tables 6–13, including paired differences, sample SD and the RA × head contrast. The generated reference is `results/paper_tables.txt`. All table values were checked against the published article. The experimental implementations are taken from the recorded recovery source with the original loss/model code preserved. Historical config and model checkpoint hashes are included with the seed results. The historical source snapshot hash was `f502c22d9801cc6510365c51e7bb52da655258bc8d329e9f51d92d4a75bbfd75`; the release layout and portable scripts produce a new source inventory.

## License and attribution

The implementation builds on [Paddle3D](https://github.com/PaddlePaddle/Paddle3D), distributed under Apache-2.0. The upstream license and per-file copyright headers remain in place. The bundled KITTI evaluator and SemanticKITTI utilities retain their own MIT notices. See [third-party notices](THIRD_PARTY_NOTICES.md) for the accompanying upstream license texts and attribution. KITTI data is governed by its separate license. Citation metadata is in `CITATION.cff`.
