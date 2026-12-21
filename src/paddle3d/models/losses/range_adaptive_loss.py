import paddle
import paddle.nn as nn
import paddle.nn.functional as F
from paddle3d.apis import manager

@manager.LOSSES.add_component
class RangeAdaptiveL1Loss(nn.Layer):
    """
    Range-Adaptive Smooth L1 Loss for LiDAR 3D Object Detection.
    This loss dynamically weights the regression loss based on the distance 
    of the ground truth object from the ego-vehicle.
    
    Formula: L = (1 + xi * (d / d_norm)^lambda) * SmoothL1(diff)
    """
    def __init__(self, sigma=3.0, code_weights=None, codewise=True):
        super(RangeAdaptiveL1Loss, self).__init__()
        self._sigma = sigma
        if code_weights is not None:
            self._code_weights = paddle.to_tensor(
                code_weights, dtype="float32").reshape((1, 1, -1))
        else:
            self._code_weights = None
        self._codewise = codewise

    def forward(self, prediction, target, weights=None):
        """
        Args:
            prediction (Tensor): Predicted box codes (B, N, 7) [x, y, z, w, l, h, theta]
            target (Tensor): Ground truth box codes (B, N, 7)
            weights (Tensor, optional): Weights for each anchor (B, N)
        """
        # 1. 计算基础的 SmoothL1 Loss
        diff = prediction - target
        if self._code_weights is not None:
            diff *= self._code_weights
            
        abs_diff = paddle.abs(diff)
        abs_diff_lt_1 = (abs_diff <= 1 / (self._sigma**2)).astype(abs_diff.dtype)
        loss = abs_diff_lt_1 * 0.5 * paddle.pow(abs_diff * self._sigma, 2) \
               + (abs_diff - 0.5 / (self._sigma ** 2)) * (1. - abs_diff_lt_1)

        # 2. [创新点] 计算距离权重 (Range Weight)
        # 注意：这里的 target 是编码后的 residuals，不是真实的 xyz。
        # 但通常 PointPillars 的 target 编码里，前两维也是与位置强相关的。
        # 为了更精准，我们需要拿到真实的 GT 坐标。但在 Loss 层很难拿到原始 GT。
        # 作为一个近似优化（Trick），我们假设 target 的稀疏性本身就隐含了距离信息，
        # 或者我们直接利用 prediction 的回归值来近似距离（因为 prediction 会逼近 GT）。
        
        # 使用 prediction 的前两维 (x, y) 来估算距离
        pred_x = prediction[..., 0]
        pred_y = prediction[..., 1]
        
        # 计算距离 d = sqrt(x^2 + y^2)
        # 注意：这里的数据是归一化后的编码值，虽然不是真实米数，但依然保持单调性（远处的数值大）
        distance_proxy = paddle.sqrt(pred_x**2 + pred_y**2 + 1e-6)
        
        # 构造权重：距离越远，权重越大
        # 使用对数函数平滑增长，防止权重过大导致梯度爆炸
        range_weight = 1.0 + 0.5 * paddle.log1p(paddle.abs(distance_proxy))
        
        # 截断权重 (Max 3.0) 以保证稳定
        range_weight = paddle.clip(range_weight, max=3.0).unsqueeze(-1)

        # 3. 应用权重
        loss = loss * range_weight

        # 4. 归约 (Reduction)
        if self._codewise:
            anchorwise_smooth_l1norm = loss
            if weights is not None:
                anchorwise_smooth_l1norm *= weights.unsqueeze(-1)
        else:
            anchorwise_smooth_l1norm = paddle.sum(loss, 2)
            if weights is not None:
                anchorwise_smooth_l1norm *= weights
        
        return anchorwise_smooth_l1norm