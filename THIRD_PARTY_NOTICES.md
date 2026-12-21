# Third-party notices

The detector is based on Paddle3D (Apache-2.0); the original license and source copyright headers are included. The code contains additional components and adaptations with their original attribution retained. The bundled KITTI evaluation code and SemanticKITTI API retain the MIT license files at their original paths.

- [Paddle3D](https://github.com/PaddlePaddle/Paddle3D) — [Apache-2.0 license](LICENSE).
- [KITTI evaluation code](https://github.com/traveller59/kitti-object-eval-python) — [MIT notice](src/paddle3d/thirdparty/kitti_object_eval_python/LICENSE).
- [SemanticKITTI API](https://github.com/PRBonn/semantic-kitti-api) — [MIT notice](src/paddle3d/thirdparty/semantic_kitti_api/LICENSE).

Reference licenses retrieved from the projects credited in the retained Paddle3D source:

| Project | License text | Upstream source |
|---|---|---|
| ADLab-AutoDrive/BEVFusion | [Apache-2.0](licenses/ADLab-AutoDrive-BEVFusion.txt) | [Original](https://raw.githubusercontent.com/ADLab-AutoDrive/BEVFusion/HEAD/LICENSE) |
| aim-uofa/AdelaiDet | [BSD (see text)](licenses/aim-uofa-AdelaiDet.txt) | [Original](https://raw.githubusercontent.com/aim-uofa/AdelaiDet/HEAD/LICENSE) |
| CVMI-Lab/PAConv | [Apache-2.0](licenses/CVMI-Lab-PAConv.txt) | [Original](https://raw.githubusercontent.com/CVMI-Lab/PAConv/HEAD/LICENSE) |
| facebookresearch/detectron2 | [Apache-2.0](licenses/facebookresearch-detectron2.txt) | [Original](https://raw.githubusercontent.com/facebookresearch/detectron2/HEAD/LICENSE) |
| facebookresearch/fvcore | [Apache-2.0](licenses/facebookresearch-fvcore.txt) | [Original](https://raw.githubusercontent.com/facebookresearch/fvcore/HEAD/LICENSE) |
| facebookresearch/pytorch3d | [BSD (see text)](licenses/facebookresearch-pytorch3d.txt) | [Original](https://raw.githubusercontent.com/facebookresearch/pytorch3d/HEAD/LICENSE) |
| fundamentalvision/BEVFormer | [Apache-2.0](licenses/fundamentalvision-BEVFormer.txt) | [Original](https://raw.githubusercontent.com/fundamentalvision/BEVFormer/HEAD/LICENSE) |
| hongzhenwang/RRPN-revise | [MIT](licenses/hongzhenwang-RRPN-revise.txt) | [Original](https://raw.githubusercontent.com/hongzhenwang/RRPN-revise/HEAD/LICENSE) |
| lzccccc/SMOKE | [MIT](licenses/lzccccc-SMOKE.txt) | [Original](https://raw.githubusercontent.com/lzccccc/SMOKE/HEAD/LICENSE) |
| open-mmlab/mmcv | [Apache-2.0](licenses/open-mmlab-mmcv.txt) | [Original](https://raw.githubusercontent.com/open-mmlab/mmcv/HEAD/LICENSE) |
| open-mmlab/mmdetection | [Apache-2.0](licenses/open-mmlab-mmdetection.txt) | [Original](https://raw.githubusercontent.com/open-mmlab/mmdetection/HEAD/LICENSE) |
| open-mmlab/mmdetection3d | [Apache-2.0](licenses/open-mmlab-mmdetection3d.txt) | [Original](https://raw.githubusercontent.com/open-mmlab/mmdetection3d/HEAD/LICENSE) |
| open-mmlab/OpenPCDet | [Apache-2.0](licenses/open-mmlab-OpenPCDet.txt) | [Original](https://raw.githubusercontent.com/open-mmlab/OpenPCDet/HEAD/LICENSE) |
| poodarchu/Det3D | [MIT](licenses/poodarchu-Det3D.txt) | [Original](https://raw.githubusercontent.com/poodarchu/Det3D/56402d4761a5b73acd23080f537599b0888cce07/LICENSE) |
| tianweiy/CenterPoint | [MIT](licenses/tianweiy-CenterPoint.txt) | [Original](https://raw.githubusercontent.com/tianweiy/CenterPoint/HEAD/LICENSE) |
| TRAILab/CaDDN | [Apache-2.0](licenses/TRAILab-CaDDN.txt) | [Original](https://raw.githubusercontent.com/TRAILab/CaDDN/HEAD/LICENSE) |
| traveller59/second.pytorch | [MIT](licenses/traveller59-second.pytorch.txt) | [Original](https://raw.githubusercontent.com/traveller59/second.pytorch/HEAD/LICENSE) |
| TRI-ML/dd3d | [MIT](licenses/TRI-ML-dd3d.txt) | [Original](https://raw.githubusercontent.com/TRI-ML/dd3d/HEAD/LICENSE.md) |
| WangYueFt/detr3d | [MIT](licenses/WangYueFt-detr3d.txt) | [Original](https://raw.githubusercontent.com/WangYueFt/detr3d/HEAD/LICENSE) |
| yifanzhang713/IA-SSD | [Apache-2.0](licenses/yifanzhang713-IA-SSD.txt) | [Original](https://raw.githubusercontent.com/yifanzhang713/IA-SSD/HEAD/LICENSE) |

The standalone distribution omits the optional BEV-LaneDet, Apollo lane dataset and lane-only loss, together with their registration imports. The DRA-Pillars model, KITTI preprocessing and evaluator are preserved.

The KITTI dataset is independently governed by its [official CC BY-NC-SA 3.0 terms](https://www.cvlibs.net/datasets/kitti/). Split lists identify the historical frames; the dataset and ground-truth crops are obtained or generated locally. The published manuscript is cited by DOI and is not included in the repository.
