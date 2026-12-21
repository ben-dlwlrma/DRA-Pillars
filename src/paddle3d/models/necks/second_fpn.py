# Copyright (c) 2022 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import numpy as np
import paddle
from paddle import nn
import paddle.nn.functional as F
from paddle3d.apis import manager
from paddle3d.models.layers.param_init import constant_init, kaiming_normal_init
from paddle3d.models.layers.activation import build_activation

__all__ = ['SecondFPN']

# ==========================================
# Mish 激活 
# ==========================================
class Mish(nn.Layer):
    def __init__(self):
        super(Mish, self).__init__()
    def forward(self, x):
        return x * paddle.tanh(F.softplus(x))
        #return F.relu(x)

# ==========================================
# AGFF: Residual Gating Unit
# 解决深浅层特征的"语义不对齐"问题
# 公式: F_out = F_deep + (F_shallow * Mask)
# 深层特征作为基础，自适应添加浅层的几何细节
# ==========================================
class ResidualGate(nn.Layer):
    """
    Residual Gating Unit for AGFF (Adaptive Gated Feature Fusion)
    
    Theory: Instead of soft-selection between deep and shallow features,
    we treat the deep feature as the "base" and adaptively add selected
    geometric details from the shallow feature onto it.
    
    Formula: F_out = F_deep + (F_shallow * Mask)
    where Mask = Sigmoid(Conv(Concat(F_deep, F_shallow)))
    """
    def __init__(self, channels, activation="mish"):
        super(ResidualGate, self).__init__()
        # Gate takes concatenated features [F_deep, F_shallow] and outputs mask
        self.gate = nn.Sequential(
            nn.Conv2D(channels * 2, channels, kernel_size=1, bias_attr=False),
            nn.BatchNorm2D(channels),
            build_activation(activation),
            nn.Conv2D(channels, channels, kernel_size=3, padding=1, bias_attr=False),
            nn.BatchNorm2D(channels),
            nn.Sigmoid()  # Mask values in [0, 1]
        )
    
    def forward(self, f_deep, f_shallow):
        """
        Args:
            f_deep: deeper feature (strong semantics, used as base), [B, C, H, W]
            f_shallow: shallower feature (strong details, selectively added), [B, C, H, W]
        Returns:
            Residual gated fusion: f_deep + (f_shallow * mask)
        """
        # Step 1: Concatenate deep and shallow features for mask generation
        cat_feat = paddle.concat([f_deep, f_shallow], axis=1)  # [B, 2C, H, W]
        
        # Step 2: Generate mask (values 0~1)
        mask = self.gate(cat_feat)  # [B, C, H, W]
        
        # Step 3: Residual gating fusion
        # Deep feature as base + adaptively selected shallow details
        output = f_deep + (f_shallow * mask)
        
        return output

@manager.NECKS.add_component
class SecondFPN(nn.Layer):
    """
    AGFF-FPN: Adaptive Gated Feature Pyramid Network
    
    Args:
        use_agff: If True, use AGFF (progressive gated fusion).
                  If False, use standard concat for ablation baseline.
    """

    def __init__(self,
                 in_channels,
                 out_channels,
                 upsample_strides,
                 use_conv_for_no_stride=False,
                 use_agff=True,
                 activation="mish"):
        super(SecondFPN, self).__init__()

        assert len(out_channels) == len(upsample_strides)
        assert len(in_channels) == len(out_channels)

        # 必须保存这个属性，主程序需要用
        self.upsample_strides = upsample_strides
        self.use_agff = use_agff  # Ablation switch for AGFF
        self.activation = activation

        self.blocks = nn.LayerList()
        
        # Store out_channels for reference
        self._out_channels = out_channels

        for i, stride in enumerate(upsample_strides):
            # 1. 上采样分支
            if stride > 1:
                stride_block = nn.Sequential(
                    nn.Conv2DTranspose(
                        in_channels[i],
                        out_channels[i],
                        stride,
                        stride=stride,
                        bias_attr=False),
                    nn.BatchNorm2D(out_channels[i]),
                    build_activation(activation),
                )
            else:
                # 这里必须转成 Python int，不能用 numpy.int64
                stride = int(np.round(1 / stride))
                
                # 如果输入通道 != 输出通道，强制使用卷积进行升维/降维
                if use_conv_for_no_stride or in_channels[i] != out_channels[i]:
                    stride_block = nn.Sequential(
                        nn.Conv2D(
                            in_channels[i],
                            out_channels[i],
                            kernel_size=3,
                            padding=1,
                            stride=stride, 
                            bias_attr=False),
                        nn.BatchNorm2D(out_channels[i]),
                        build_activation(activation),
                    )
                else:
                    stride_block = nn.Sequential()
            
            self.blocks.append(stride_block)

        # AGFF modules (only created when use_agff=True)
        if self.use_agff:
            # 2. AGFF: Residual fusion gates (N-1 gates for N feature levels)
            # All out_channels should be the same for pairwise fusion
            self.fusion_gates = nn.LayerList()
            for i in range(len(out_channels) - 1):
                # Gate operates on out_channels[0] (assuming all are equal after upsampling)
                self.fusion_gates.append(
                    ResidualGate(out_channels[0], activation=activation))
            
            # 3. Output projection to maintain compatibility with head (384 channels)
            # Fused output has out_channels[0], project to sum(out_channels)
            total_out_channels = sum(out_channels)
            self.output_proj = nn.Sequential(
                nn.Conv2D(out_channels[0], total_out_channels, kernel_size=1, bias_attr=False),
                nn.BatchNorm2D(total_out_channels),
                build_activation(activation)
            )
        else:
            # Baseline: concat mode - no fusion gates needed
            # Output will be sum(out_channels) directly from concat
            self.fusion_gates = None
            self.output_proj = None

        self.init_weights()

    def init_weights(self):
        for m in self.sublayers():
            if isinstance(m, nn.Conv2DTranspose):
                kaiming_normal_init(m.weight)
            elif isinstance(m, nn.BatchNorm2D):
                constant_init(m.weight, value=1)
                constant_init(m.bias, value=0)

    def forward(self, x):
        """
        Forward pass with AGFF/Concat switch for ablation.
        
        Args:
            x: list of multi-scale features [F0, F1, F2, ...]
               F0 is shallowest (highest resolution), F[-1] is deepest
        
        Returns:
            Fused feature map with sum(out_channels) channels
        """
        # Step 1: Upsample all features to the same resolution
        upsampled = []
        for i in range(len(x)):
            u = self.blocks[i](x[i])
            upsampled.append(u)
        
        if self.use_agff:
            # ===== AGFF Mode: Progressive pairwise gated fusion =====
            # Start from the deepest feature
            fused = upsampled[-1]  # Deepest feature as starting point
            
            # Progressively fuse with shallower features
            # For 3 levels: fuse(fuse(F2, F1), F0)
            gate_idx = 0
            for i in range(len(upsampled) - 2, -1, -1):
                # i goes from second-deepest to shallowest
                # f_deep = current fused result, f_shallow = upsampled[i]
                fused = self.fusion_gates[gate_idx](fused, upsampled[i])
                gate_idx += 1
            
            # Project to expected output channels (for head compatibility)
            out = self.output_proj(fused)
        else:
            # ===== Baseline Mode: Standard concatenation =====
            # Concat all upsampled features along channel dimension
            # Output: [B, sum(out_channels), H, W] - matches head's expected input
            out = paddle.concat(upsampled, axis=1)
        
        return out
