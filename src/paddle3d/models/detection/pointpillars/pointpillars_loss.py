# Copyright (c) 2022 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import paddle
import paddle.nn as nn
import paddle.nn.functional as F

from paddle3d.apis import manager
from paddle3d.models.detection.pointpillars.pointpillars_coder import PointPillarsCoder

__all__ = [
    "PointPillarsLoss", "SigmoidFocalClassificationLoss",
    "WeightedSmoothL1RegressionLoss", "WeightedSoftmaxClassificationLoss"
]


@manager.LOSSES.add_component
class PointPillarsLoss(nn.Layer):
    def __init__(self,
                 num_classes,
                 classification_loss,
                 regression_loss,
                 direction_loss=None,
                 classification_loss_weight=1.0,
                 regression_loss_weight=2.0,
                 direction_loss_weight=1.0,
                 iou_loss_weight=1.0,  # 新增: IoU Loss 权重
                 fg_cls_weight=1.0,
                 bg_cls_weight=1.0,
                 encode_rot_error_by_sin=True,
                 use_direction_classifier=True,
                 encode_background_as_zeros=True,
                 box_code_size=7,
                 use_ra_loss=True,
                 lambda_ra=0.5):
        super(PointPillarsLoss, self).__init__()

        self.num_classes = num_classes

        self.cls_loss = classification_loss
        self.cls_loss_w = classification_loss_weight

        # ============================================================
        # SAFETY CHECK: Force baseline regression loss when use_ra_loss=False
        # This prevents accidental use of RangeAdaptiveL1Loss in ablation studies
        # ============================================================
        if not use_ra_loss:
            # Check if the provided regression_loss is RangeAdaptiveL1Loss
            reg_loss_class_name = regression_loss.__class__.__name__
            if 'RangeAdaptive' in reg_loss_class_name:
                print(f"[ABLATION WARNING] use_ra_loss=False but regression_loss is {reg_loss_class_name}.")
                print("[ABLATION WARNING] Overriding to WeightedSmoothL1RegressionLoss for baseline consistency.")
                # Create baseline regression loss with same parameters
                # Note: WeightedSmoothL1RegressionLoss is defined later in this file,
                # but Python resolves it at runtime when __init__ is called
                from paddle3d.models.detection.pointpillars.pointpillars_loss import WeightedSmoothL1RegressionLoss
                self.reg_loss = WeightedSmoothL1RegressionLoss(
                    sigma=getattr(regression_loss, '_sigma', 3.0),
                    code_weights=None,  # Use default (no code weights)
                    codewise=getattr(regression_loss, '_codewise', True)
                )
            else:
                self.reg_loss = regression_loss
        else:
            self.reg_loss = regression_loss
        
        self.reg_loss_w = regression_loss_weight
        self.dir_loss = direction_loss
        self.dir_loss_w = direction_loss_weight
        self.iou_loss_w = iou_loss_weight # 新增权重

        self.iou_loss = nn.BCELoss(reduction='none')

        self.fg_cls_weight = fg_cls_weight
        self.bg_cls_weight = bg_cls_weight

        self.encode_rot_error_by_sin = encode_rot_error_by_sin
        self.use_direction_classifier = use_direction_classifier
        self.encode_background_as_zeros = encode_background_as_zeros
        self.box_code_size = box_code_size
        
        # RA-Loss: Range-Adaptive Loss ablation switch and hyperparameter
        # use_ra_loss: Whether to apply distance-based weighting (ablation switch)
        # lambda_ra: Controls the strength of distance-based weighting
        self.use_ra_loss = use_ra_loss
        self.lambda_ra = lambda_ra

    def compute_loss_weights(self, labels):
        """get cls_weights and reg_weights from labels.
        """
        cared = labels >= 0
        foregrounds = (labels > 0).astype('float32')
        backgrounds = (labels == 0).astype("float32")
        cls_weights = self.bg_cls_weight * backgrounds + self.fg_cls_weight * foregrounds
        reg_weights = foregrounds

        fg_normalizer = foregrounds.sum(1, keepdim=True)
        reg_weights /= paddle.clip(fg_normalizer, min=1.0)
        cls_weights /= paddle.clip(fg_normalizer, min=1.0)

        return cls_weights, reg_weights, cared

    def compute_ra_weights(self, reg_targets, anchors, labels):
        """
        Compute Range-Adaptive (RA) weights for classification loss.
        
        Theory: Objects farther from the LiDAR sensor are harder to detect due to
        sparse point density. RA-Loss increases the loss weight for distant objects
        to compensate for the long-tail distribution of LiDAR points.
        
        Formula: ω_i = 1 + λ * log(1 + d_i)
        where d_i = sqrt(x² + y² + z²) is the Euclidean distance from LiDAR origin.
        
        Args:
            reg_targets: [B, N, 7] encoded regression targets (xt, yt, zt, wt, lt, ht, rt)
            anchors: [N, 7] or [B, N, 7] anchor boxes (xa, ya, za, wa, la, ha, ra)
            labels: [B, N] anchor labels (>0 for foreground)
        
        Returns:
            ra_weights: [B, N] range-adaptive weights for each anchor
        """
        # Handle anchor dimensions - ensure [B, N, 7]
        if len(anchors.shape) == 2:
            anchors = anchors.unsqueeze(0)  # [1, N, 7]
        
        # Extract anchor parameters
        xa = anchors[..., 0]  # [B, N]
        ya = anchors[..., 1]
        za = anchors[..., 2]
        wa = anchors[..., 3]
        la = anchors[..., 4]
        ha = anchors[..., 5]
        
        # Extract encoded offsets from reg_targets
        xt = reg_targets[..., 0]  # [B, N]
        yt = reg_targets[..., 1]
        zt = reg_targets[..., 2]
        
        # Decode GT centers: reverse the encoding formula
        # Encoding: xt = (xg - xa) / diagonal, yt = (yg - ya) / diagonal, zt = (zg - za) / ha
        # Decoding: xg = xt * diagonal + xa, yg = yt * diagonal + ya, zg = zt * ha + za
        diagonal = paddle.sqrt(la ** 2 + wa ** 2)  # [B, N]
        
        xg = xt * diagonal + xa  # GT x-coordinate
        yg = yt * diagonal + ya  # GT y-coordinate  
        zg = zt * ha + za        # GT z-coordinate
        
        # Calculate Euclidean distance from LiDAR origin (0, 0, 0)
        # d_i = sqrt(x² + y² + z²)
        d_i = paddle.sqrt(xg ** 2 + yg ** 2 + zg ** 2)  # [B, N]
        
        # Compute RA weight: ω = 1 + λ * log(1 + d)
        # log(1 + d) ensures: d=0 → weight=1, d increases → weight increases smoothly
        omega = 1.0 + self.lambda_ra * paddle.log(1.0 + d_i)  # [B, N]
        
        # Only apply RA weights to foreground anchors (labels > 0)
        # Background anchors keep weight = 1.0
        fg_mask = (labels > 0).astype('float32')  # [B, N]
        ra_weights = omega * fg_mask + (1.0 - fg_mask)  # fg: omega, bg: 1.0
        
        return ra_weights

    def compute_cls_loss(self, cls_preds, cls_targets, cls_weights):
        cls_targets_onehot = F.one_hot(cls_targets, self.num_classes + 1)
        if self.encode_background_as_zeros:
            cls_targets_onehot = cls_targets_onehot[..., 1:]

        cls_loss = self.cls_loss(
            cls_preds, cls_targets_onehot, weights=cls_weights)  # [N, M]

        return cls_loss

    def compute_reg_loss(self, box_preds, reg_targets, reg_weights):
        if self.encode_rot_error_by_sin:
            # sin(pred - target) = sin(pred)cos(target) - cos(pred)sin(target)
            rad_pred_encoding = paddle.sin(box_preds[..., -1:]) * paddle.cos(
                reg_targets[..., -1:])
            rad_target_encoding = paddle.cos(box_preds[..., -1:]) * paddle.sin(
                reg_targets[..., -1:])
            box_preds = paddle.concat([box_preds[..., :-1], rad_pred_encoding],
                                      axis=-1)
            reg_targets = paddle.concat(
                [reg_targets[..., :-1], rad_target_encoding], axis=-1)

        reg_loss = self.reg_loss(
            box_preds, reg_targets, weights=reg_weights)  # [N, M]

        return reg_loss
    
    def compute_iou_loss(self, iou_preds, box_preds, reg_targets, anchors, reg_weights):
        """
        计算 IoU Loss
        1. 解码预测框 (box_preds)
        2. 解码真值框 (reg_targets)
        3. 计算两者 IoU 作为 target
        4. 计算 BCELoss
        """
        batch_size = box_preds.shape[0]
        
        # 1. 筛选出正样本 (前景)
        # reg_weights > 0 的地方是前景
        pos_mask = (reg_weights > 0).astype('bool')
        if not pos_mask.any():
            return paddle.to_tensor(0.0)

        # The generator stores one anchor bank shared by the batch.  Broadcast
        # it before boolean indexing so batch_size > 1 follows the same path.
        if len(anchors.shape) == 2:
            anchors = paddle.broadcast_to(
                anchors.unsqueeze(0),
                [box_preds.shape[0], anchors.shape[0], anchors.shape[1]])

        # 提取前景的预测值和 Anchor
        pos_box_preds = box_preds[pos_mask]     # [M, 7]
        pos_reg_targets = reg_targets[pos_mask] # [M, 7]
        pos_anchors = anchors[pos_mask]         # [M, 7]
        pos_iou_preds = iou_preds[pos_mask]     # [M, 1]

        # 2. 解码 (Decode) 得到真实坐标
        # 因为 reg_loss 是针对 encoded offsets 算的，但算 IoU 必须用真实坐标
        decoded_pred_boxes = PointPillarsCoder.decode(pos_box_preds.unsqueeze(0), pos_anchors.unsqueeze(0)).squeeze(0)
        decoded_gt_boxes = PointPillarsCoder.decode(pos_reg_targets.unsqueeze(0), pos_anchors.unsqueeze(0)).squeeze(0)

        # 3. 计算 IoU (Predict vs GT).  The helper is part of the
        # target-assigner package; the custom op remains the historical CUDA
        # implementation used by confirmatory training.
        from paddle3d.models.heads.roi_heads.target_assigner.iou3d_nms_utils import \
            boxes_iou3d_gpu
        # boxes_iou3d_gpu 接收 [N, 7]
        # 注意: 需要确保在 GPU 上
        iou_targets = boxes_iou3d_gpu(decoded_pred_boxes, decoded_gt_boxes)
        # 取对角线 (自己跟自己的 GT 比)
        iou_targets = paddle.diag(iou_targets).unsqueeze(-1) # [M, 1]
        
        # 截断 target 在 [0, 1] 之间并停止梯度 (Target 不需要梯度)
        iou_targets = paddle.clip(iou_targets, 0.0, 1.0).detach()

        # 4. 计算 Loss
        loss = self.iou_loss(pos_iou_preds, iou_targets)
        
        # 归一化
        num_pos = pos_mask.sum().astype('float32')
        return loss.sum() / paddle.clip(num_pos, min=1.0)

    def compute_fg_bg_loss(self, cls_loss, labels):
        # cls_loss: [N, num_anchors, num_class]
        # labels: [N, num_anchors]
        batch_size = cls_loss.shape[0]
        if cls_loss.shape[-1] == 1 or len(cls_loss.shape) == 2:
            cls_fg_loss = (labels > 0).astype(
                cls_loss.dtype) * cls_loss.reshape((batch_size, -1))
            cls_bg_loss = (labels == 0).astype(
                cls_loss.type) * cls_loss.reshape((batch_size, -1))
            cls_fg_loss = cls_fg_loss.sum() / batch_size
            cls_bg_loss = cls_bg_loss.sum() / batch_size
        else:
            cls_fg_loss = cls_loss[..., 1:].sum() / batch_size
            cls_bg_loss = cls_loss[..., 0].sum() / batch_size

        cls_fg_loss /= self.fg_cls_weight
        cls_bg_loss /= self.bg_cls_weight

        return cls_fg_loss, cls_bg_loss

    def compute_dir_cls_loss(self, dir_preds, reg_targets, labels, anchors):
        # batch_size = dir_preds.shape[0]
        # anchors = paddle.broadcast_to(anchors, [batch_size] + anchors.shape)
        rot_gt = reg_targets[..., -1] + anchors[..., -1]
        dir_targets = (rot_gt > 0).astype("int32")

        weights = (labels > 0).astype(dir_preds.dtype)
        weights /= paddle.clip(weights.sum(-1, keepdim=True), min=1.0)
        dir_loss = self.dir_loss(dir_preds, dir_targets, weights=weights)

        return dir_loss

    def forward(self,
                box_preds,
                cls_preds,
                reg_targets,
                labels,
                dir_preds=None,
                anchors=None,
                iou_preds=None):
        cls_weights, reg_weights, cared = self.compute_loss_weights(labels)
        cls_targets = labels * cared.astype(labels.dtype)

        cls_loss = self.compute_cls_loss(cls_preds, cls_targets, cls_weights)
        reg_loss = self.compute_reg_loss(box_preds, reg_targets, reg_weights)
        
        # RA-Loss: Apply range-adaptive weights to classification loss
        # This increases the loss weight for distant objects to handle
        # the long-tail distribution of LiDAR point density
        # Only applied when use_ra_loss=True (ablation switch)
        if self.use_ra_loss and self.lambda_ra > 0 and anchors is not None:
            ra_weights = self.compute_ra_weights(reg_targets, anchors, labels)  # [B, N]
            # cls_loss shape: [B, N, C] or [B, N]
            # ra_weights shape: [B, N]
            if len(cls_loss.shape) == 3:
                ra_weights = ra_weights.unsqueeze(-1)  # [B, N, 1] for broadcasting
            cls_loss = cls_loss * ra_weights

        batch_size = box_preds.shape[0]
        total_loss = self.reg_loss_w * (reg_loss.sum(
        ) / batch_size) + self.cls_loss_w * (cls_loss.sum() / batch_size)

        loss_dict = dict(loss=total_loss)

        # 新增: IoU Loss 计算逻辑 
        if iou_preds is not None and anchors is not None:
            # 只有当模型输出了 iou_preds 时才计算
            iou_loss = self.compute_iou_loss(iou_preds, box_preds, reg_targets, anchors, reg_weights)
            total_loss += self.iou_loss_w * iou_loss
            loss_dict['iou_loss'] = iou_loss
            loss_dict['loss'] = total_loss # 更新总 Loss

        if self.use_direction_classifier:
            dir_loss = self.compute_dir_cls_loss(dir_preds, reg_targets, labels,
                                                 anchors)
            total_loss += self.dir_loss_w * (dir_loss.sum() / batch_size)
            loss_dict.update(dict(loss=total_loss))

        return loss_dict


@manager.LOSSES.add_component
class SigmoidFocalClassificationLoss(nn.Layer):
    """
    Sigmoid focal cross entropy loss.

    Focal loss down-weights well classified examples and focusses on the hard
    examples. See https://arxiv.org/pdf/1708.02002.pdf for the loss definition.

    Args:
        gamma: exponent of the modulating factor (1 - p_t) ^ gamma.
        alpha: optional alpha weighting factor to balance positives vs negatives.
    """

    def __init__(self, gamma=2.0, alpha=0.25):
        super(SigmoidFocalClassificationLoss, self).__init__()
        self._alpha = alpha
        self._gamma = gamma

    def forward(self, prediction, target, weights, class_indices=None):
        """
        Compute loss function.

        Args:
            prediction: A float tensor of shape [batch_size, num_anchors,
                num_classes] representing the predicted logits for each class
            target: A float tensor of shape [batch_size, num_anchors,
                num_classes] representing one-hot encoded classification targets
            weights: a float tensor of shape [batch_size, num_anchors]
            class_indices: (Optional) A 1-D integer tensor of class indices.
                If provided, computes loss only for the specified class indices.

        Returns:
            loss: a float tensor of shape [batch_size, num_anchors, num_classes]
                representing the value of the loss function.
        """
        weights = weights.unsqueeze(2)
        if class_indices is not None:
            mask = paddle.zeros((prediction.shape[2], ), dtype=prediction.dtype)
            mask[class_indices] = 1.
            weights *= mask.reshape((1, 1, -1))

        per_entry_cross_entropy = paddle.clip(
            prediction, min=0) - prediction * target.astype(
                prediction.dtype) + paddle.log1p(
                    paddle.exp(-paddle.abs(prediction)))

        pred_prob = F.sigmoid(prediction)
        p_t = (target * pred_prob) + ((1 - target) * (1 - pred_prob))
        modulating_factor = 1.0
        if self._gamma:
            modulating_factor = paddle.pow(1.0 - p_t, self._gamma)
        alpha_weight_factor = 1.0
        if self._alpha is not None:
            alpha_weight_factor = target * self._alpha + (1 - target) * (
                1 - self._alpha)

        focal_cross_entropy_loss = modulating_factor * alpha_weight_factor * per_entry_cross_entropy

        return focal_cross_entropy_loss * weights


@manager.LOSSES.add_component
class WeightedSmoothL1RegressionLoss(nn.Layer):
    """
    Smooth L1 regression loss function.

    The smooth L1_loss is defined elementwise as .5 x^2 if |x|<1 and |x|-.5
    otherwise, where x is the difference between predictions and target.

    See also Equation (3) in the Fast R-CNN paper by Ross Girshick (ICCV 2015)
    """

    def __init__(self, sigma=3.0, code_weights=None, codewise=True):
        super(WeightedSmoothL1RegressionLoss, self).__init__()
        self._sigma = sigma
        if code_weights is not None:
            self._code_weights = paddle.to_tensor(
                code_weights, dtype="float32").reshape((1, 1, -1))
        else:
            self._code_weights = None
        self._codewise = codewise

    def forward(self, prediction, target, weights=None):
        """Compute loss function.

        Args:
            prediction: A float tensor of shape [batch_size, num_anchors,
                code_size] representing the (encoded) predicted locations of objects.
            target: A float tensor of shape [batch_size, num_anchors,
                code_size] representing the regression targets
            weights: a float tensor of shape [batch_size, num_anchors]

        Returns:
            loss: a float tensor of shape [batch_size, num_anchors] tensor
                representing the value of the loss function.
        """
        diff = prediction - target
        if self._code_weights is not None:
            diff *= self._code_weights
        abs_diff = paddle.abs(diff)
        abs_diff_lt_1 = (abs_diff <= 1 / (self._sigma**2)).astype(
            abs_diff.dtype)
        loss = abs_diff_lt_1 * 0.5 * paddle.pow(abs_diff * self._sigma, 2) \
               + (abs_diff - 0.5 / (self._sigma ** 2)) * (1. - abs_diff_lt_1)
        if self._codewise:
            anchorwise_smooth_l1norm = loss
            if weights is not None:
                anchorwise_smooth_l1norm *= weights.unsqueeze(-1)
        else:
            anchorwise_smooth_l1norm = paddle.sum(loss, 2)
            if weights is not None:
                anchorwise_smooth_l1norm *= weights
        return anchorwise_smooth_l1norm


@manager.LOSSES.add_component
class WeightedSoftmaxClassificationLoss(nn.Layer):
    def __init__(self, logit_scale=1.):
        super(WeightedSoftmaxClassificationLoss, self).__init__()
        self._logit_scale = logit_scale

    def forward(self, prediction, target, weights=None):
        """
        Compute loss function.
        Args:
            prediction: A float tensor of shape [batch_size, num_anchors,
                num_classes] representing the predicted logits for each class
            target: A float tensor of shape [batch_size, num_anchors,
                num_classes] representing one-hot encoded classification targets
            weights: a float tensor of shape [batch_size, num_anchors]

        Returns:
            loss: a float tensor of shape [batch_size, num_anchors]
                representing the value of the loss function.
        """

        num_classes = prediction.shape[-1]
        prediction /= self._logit_scale

        per_row_cross_ent = F.cross_entropy(
            prediction.reshape((-1, num_classes)),
            target.reshape((-1, 1)),
            reduction="none")

        return per_row_cross_ent.reshape(weights.shape) * weights
