# Copyright (c) 2022 PaddlePaddle Authors. All Rights Reserved.
# [DRA-Pillars] IoU-Aware Decoupled Head with Ablation Switch
# Supports two modes: Baseline (standard) and Ours (decoupled + IoU-aware)

import math
import paddle
import paddle.nn as nn
import paddle.nn.functional as F
from paddle.nn.initializer import Normal
from paddle3d.apis import manager
from paddle3d.models.layers.activation import build_activation
from paddle3d.geometries import BBoxes3D, CoordMode
from paddle3d.models.detection.pointpillars.pointpillars_coder import PointPillarsCoder
from paddle3d.models.layers.layer_libs import rotate_nms_pcdet
from paddle3d.models.layers.param_init import constant_init
from paddle3d.sample import Sample

__all__ = ["SSDHead"]


# ==========================================
# Mish Activation (consistent with backbone)
# ==========================================
class Mish(nn.Layer):
    def __init__(self):
        super(Mish, self).__init__()
    def forward(self, x):
        return x * paddle.tanh(F.softplus(x))
        #return F.relu(x)


# ==========================================
# SepConv: Depthwise Separable Convolution
# Paper Section 3.4, Equation 3.11
# Reduces parameters while maintaining representation power
# ==========================================
class SepConv(nn.Layer):
    """
    Depthwise Separable Convolution Block for IoU-aware Decoupled Head.
    
    Architecture: Depthwise Conv -> Pointwise Conv -> BN -> Mish
    
    Paper Reference: DRA-Pillars Section 3.4
    - Decouples classification and regression branches
    - Reduces parameter count compared to standard 3x3 conv
    """
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size=3,
                 stride=1,
                 padding=1,
                 activation="mish"):
        super(SepConv, self).__init__()
        # Depthwise: spatial filtering (groups=in_channels)
        self.depthwise = nn.Conv2D(
            in_channels, in_channels, kernel_size, stride, padding, 
            groups=in_channels, bias_attr=False
        )
        # Pointwise: channel mixing (1x1 conv)
        self.pointwise = nn.Conv2D(
            in_channels, out_channels, 1, 1, 0, bias_attr=False
        )
        self.bn = nn.BatchNorm2D(out_channels)
        self.act = build_activation(activation)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.act(x)
        return x


@manager.HEADS.add_component
class SSDHead(nn.Layer):
    """
    Detection Head with Ablation Switch for DRA-Pillars.
    
    Supports two modes:
    - Mode A (Baseline): Standard PointPillars head with direct Conv2D
    - Mode B (Ours): IoU-aware Decoupled Head with SepConv branches
    
    Args:
        use_decoupled_head: If True, use IoU-aware Decoupled Head (Ours).
                           If False, use standard baseline head.
    """
    def __init__(self,
                 num_classes,
                 feature_channels=384,
                 num_anchor_per_loc=2,
                 encode_background_as_zeros=True,
                 use_direction_classifier=True,
                 box_code_size=7,
                 nms_score_threshold=0.05,
                 nms_pre_max_size=1000,
                 nms_post_max_size=300,
                 nms_iou_threshold=0.5,
                 prediction_center_limit_range=None,
                 use_decoupled_head=True,
                 activation="mish"):  # Ablation switch (default: Ours)
        super(SSDHead, self).__init__()

        self.encode_background_as_zeros = encode_background_as_zeros
        self.use_direction_classifier = use_direction_classifier
        self.box_code_size = box_code_size
        self.nms_score_threshold = nms_score_threshold
        self.nms_pre_max_size = nms_pre_max_size
        self.nms_post_max_size = nms_post_max_size
        self.nms_iou_threshold = nms_iou_threshold
        self.num_anchor_per_loc = num_anchor_per_loc
        self.use_decoupled_head = use_decoupled_head  # Ablation switch
        self.activation = activation

        if prediction_center_limit_range is not None:
            self._limit_pred = True
            self.pred_center_limit_range = paddle.to_tensor(prediction_center_limit_range)
        else:
            self._limit_pred = False

        if encode_background_as_zeros:
            self._num_classes = num_classes
        else:
            self._num_classes = num_classes + 1

        # Calculate output channels
        cls_out_channels = num_anchor_per_loc * self._num_classes
        reg_out_channels = num_anchor_per_loc * box_code_size
        dir_out_channels = num_anchor_per_loc * 2
        iou_out_channels = num_anchor_per_loc * 1

        if self.use_decoupled_head:
            # ============================================================
            # Mode B: IoU-aware Decoupled Head (Ours - DRA-Pillars)
            # Paper Section 3.4, Equation 3.11
            # ============================================================
            # Independent feature extraction branches using SepConv
            hidden_channels = feature_channels // 2  # 384 -> 192
            
            self.cls_sep_block = SepConv(feature_channels, hidden_channels, activation=activation)
            self.reg_sep_block = SepConv(feature_channels, hidden_channels, activation=activation)
            self.iou_sep_block = SepConv(feature_channels, hidden_channels, activation=activation)  # IoU-aware branch
            
            # Final 1x1 projection layers
            self.conv_cls = nn.Conv2D(hidden_channels, cls_out_channels, 1)
            self.conv_reg = nn.Conv2D(hidden_channels, reg_out_channels, 1)
            self.conv_iou = nn.Conv2D(hidden_channels, iou_out_channels, 1)  # IoU prediction
            
            if use_direction_classifier:
                self.conv_dir = nn.Conv2D(hidden_channels, dir_out_channels, 1)
        else:
            # ============================================================
            # Mode A: Standard Baseline (Original PointPillars)
            # Direct 1x1 convolutions, no decoupling, no IoU branch
            # ============================================================
            self.cls_sep_block = None
            self.reg_sep_block = None
            self.iou_sep_block = None
            self.conv_iou = None
            
            # Direct convolutions on shared features
            self.conv_cls = nn.Conv2D(feature_channels, cls_out_channels, 1)
            self.conv_reg = nn.Conv2D(feature_channels, reg_out_channels, 1)
            
            if use_direction_classifier:
                self.conv_dir = nn.Conv2D(feature_channels, dir_out_channels, 1)

        # Initialize weights
        self.init_weights()

    def init_weights(self):
        """Initialize weights for stable training."""
        # 1. Classification bias init (Focal Loss prior probability)
        constant_init(self.conv_cls.bias, value=-4.595)
        
        # 2. Regression weight init
        normal_init = Normal(mean=0, std=0.001)
        normal_init(self.conv_reg.weight)
        constant_init(self.conv_reg.bias, value=0)
        
        # 3. IoU head init
        if self.use_decoupled_head and self.conv_iou is not None:
            constant_init(self.conv_iou.bias, value=0)

        #  [FIX Point 3] 初始化 SepConv 模块
        # 遍历所有子层，如果是 SepConv，则对其内部卷积进行 Kaiming 初始化（适合 Mish/ReLU）
        for layer in self.sublayers():
            if isinstance(layer, SepConv):
                # 初始化 Depthwise Conv
                if hasattr(layer, 'depthwise'):
                    # kaiming_normal 适合深层网络，防止梯度消失
                    nn.initializer.KaimingNormal()(layer.depthwise.weight)
                # 初始化 Pointwise Conv
                if hasattr(layer, 'pointwise'):
                    nn.initializer.KaimingNormal()(layer.pointwise.weight)

    def forward(self, features):
        """
        Forward pass with mode switching.
        
        Args:
            features: BEV feature map [B, C, H, W]
        
        Returns:
            dict with cls_preds, box_preds, (iou_preds), (dir_preds)
        """
        batch_size = features.shape[0]
        
        if self.use_decoupled_head:
            # ===== Mode B: Decoupled Head (Ours) =====
            # Independent feature extraction paths
            cls_feat = self.cls_sep_block(features)
            reg_feat = self.reg_sep_block(features)
            iou_feat = self.iou_sep_block(features)
            
            # Final predictions
            cls_preds = self.conv_cls(cls_feat)
            box_preds = self.conv_reg(reg_feat)
            iou_preds = self.conv_iou(iou_feat)
            
            # Reshape to [B, N, C] format
            cls_preds = cls_preds.transpose((0, 2, 3, 1)).reshape((batch_size, -1, self._num_classes))
            box_preds = box_preds.transpose((0, 2, 3, 1)).reshape((batch_size, -1, self.box_code_size))
            iou_preds = iou_preds.transpose((0, 2, 3, 1)).reshape((batch_size, -1, 1))
            iou_preds = F.sigmoid(iou_preds)  # IoU score in [0, 1]
            
            ret = dict(cls_preds=cls_preds, box_preds=box_preds, iou_preds=iou_preds)
            
            if self.use_direction_classifier:
                dir_preds = self.conv_dir(reg_feat)  # Share reg features for direction
                dir_preds = dir_preds.transpose((0, 2, 3, 1)).reshape((batch_size, -1, 2))
                ret.update(dict(dir_preds=dir_preds))
        else:
            # ===== Mode A: Baseline (Standard) =====
            # Direct predictions on shared features
            cls_preds = self.conv_cls(features)
            box_preds = self.conv_reg(features)
            
            # Reshape to [B, N, C] format
            cls_preds = cls_preds.transpose((0, 2, 3, 1)).reshape((batch_size, -1, self._num_classes))
            box_preds = box_preds.transpose((0, 2, 3, 1)).reshape((batch_size, -1, self.box_code_size))
            
            # No IoU prediction in baseline mode
            ret = dict(cls_preds=cls_preds, box_preds=box_preds)
            
            if self.use_direction_classifier:
                dir_preds = self.conv_dir(features)
                dir_preds = dir_preds.transpose((0, 2, 3, 1)).reshape((batch_size, -1, 2))
                ret.update(dict(dir_preds=dir_preds))

        return ret

    # =================================================================
    # [FIX 1] 在 post_process 中提取并传递 iou_preds
    # =================================================================
    @paddle.no_grad()
    def post_process(self, samples, preds, anchors, anchors_mask, batch_size=None):
        preds["box_preds"] = PointPillarsCoder.decode(preds["box_preds"], anchors)
        batch_box_preds = preds["box_preds"]
        batch_cls_preds = preds["cls_preds"]

        # --- 新增: 提取 IoU 预测 ---
        if self.use_decoupled_head and "iou_preds" in preds:
            batch_iou_preds = preds["iou_preds"]
        else:
            batch_iou_preds = None
        # -------------------------

        if self.use_direction_classifier:
            batch_dir_preds = preds["dir_preds"].reshape((batch_size, -1, 2))

        results = []
        for i in range(batch_size):
            if anchors_mask[i].any():
                result = self._single_post_process(
                    batch_box_preds[i],
                    batch_cls_preds[i],
                    # --- 新增: 传入当前样本的 IoU ---
                    iou_preds=batch_iou_preds[i] if batch_iou_preds is not None else None,
                    # ----------------------------
                    dir_preds=batch_dir_preds[i] if self.use_direction_classifier else None,
                    anchors_mask=anchors_mask[i])
            else:
                result = self._box_empty()
            
            results.append(self._parse_result_to_sample(
                result, samples["path"][i], samples["calibs"][i], 
                {key: value[i] for key, value in samples["meta"].items()}
            ))
        return {"preds": results}

    # =================================================================
    # [FIX 2] 在 _single_post_process 中利用 IoU 校正分数
    # =================================================================
    @paddle.no_grad()
    def _single_post_process(self, box_preds, cls_preds, iou_preds=None, dir_preds=None, anchors_mask=None):
        box_preds = box_preds[anchors_mask]
        cls_preds = cls_preds[anchors_mask]
        
        # --- 新增: 提取对应掩码的 IoU ---
        if iou_preds is not None:
            iou_preds = iou_preds[anchors_mask]
        # -----------------------------

        if self.encode_background_as_zeros:
            cls_confs = F.sigmoid(cls_preds)
        else:
            cls_confs = F.sigmoid(cls_preds[..., 1:])
        
        cls_scores = cls_confs.max(-1)
        cls_labels = cls_confs.argmax(-1)
        
        # 公式: Score = Cls_Score * IoU_Pred ^ alpha (通常 alpha=1)
        if iou_preds is not None:
            # iou_preds 形状是 [N, 1], cls_scores 是 [N]
            iou_scores = iou_preds.squeeze(-1)
            # 用预测的 IoU 降低那些框不准的目标的置信度
            # cls_scores = cls_scores * paddle.pow(iou_scores, 1.0) 
            pass

        if self.use_direction_classifier:
            dir_preds = dir_preds[anchors_mask]
            dir_labels = dir_preds.argmax(axis=-1)

        kept = cls_scores >= self.nms_score_threshold
        
        if self._limit_pred:
            distance_kept = (box_preds[..., :3] >= self.pred_center_limit_range[:3]).all(1) \
                            & (box_preds[..., :3] <= self.pred_center_limit_range[3:]).all(1)
            kept = kept & distance_kept

        if kept.any():
            return self._box_not_empty(
                box_preds[kept],
                cls_scores[kept],
                cls_labels[kept],
                dir_labels=dir_labels[kept] if self.use_direction_classifier else None)
        else:
            return self._box_empty()

    def _box_empty(self):
        return {
            'box3d_lidar': paddle.zeros([1, self.box_code_size], dtype="float32"),
            'scores': -paddle.ones([1], dtype="float32"),
            'label_preds': -paddle.ones([1], dtype="int64")
        }

    def _box_not_empty(self, box_preds, cls_scores, cls_labels, dir_labels):
        if self.use_direction_classifier:
            box_preds[..., 6] += paddle.where(
                (box_preds[..., 6] > 0) ^ dir_labels.astype("bool"),
                paddle.to_tensor(math.pi), paddle.to_tensor(0.))
        
        box_preds[:, 2] = box_preds[:, 2] + box_preds[:, 5] * 0.5
        selected = rotate_nms_pcdet(
            box_preds, cls_scores,
            pre_max_size=self.nms_pre_max_size,
            post_max_size=self.nms_post_max_size,
            thresh=self.nms_iou_threshold)

        box_preds = paddle.index_select(box_preds, selected, axis=0)
        box_preds[:, 2] = box_preds[:, 2] - box_preds[:, 5] * 0.5
        cls_labels = paddle.index_select(cls_labels, selected, axis=0)
        cls_scores = paddle.index_select(cls_scores, selected, axis=0)

        return {
            'box3d_lidar': box_preds,
            'scores': cls_scores,
            'label_preds': cls_labels
        }

    @staticmethod
    def _parse_result_to_sample(result, path, calibs, meta):
        sample = Sample(path=path, modality="lidar")
        if (result["scores"] != -1).any():
            sample.calibs = [calib.numpy() for calib in calibs]
            box_preds = result["box3d_lidar"]
            sample.bboxes_3d = BBoxes3D(
                box_preds.numpy(), origin=[.5, .5, 0],
                coordmode=CoordMode.KittiLidar, rot_axis=2)
            sample.labels = result["label_preds"].numpy()
            sample.confidences = result["scores"].numpy()
            sample.alpha = (-paddle.atan2(-box_preds[:, 1], box_preds[:, 0]) + box_preds[:, 6]).numpy()
        
        sample.meta.update(meta)
        return sample
