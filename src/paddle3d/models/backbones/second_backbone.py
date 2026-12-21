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

import math

import paddle
import paddle.nn as nn
import paddle.nn.functional as F
from paddle import ParamAttr
from paddle.nn.initializer import Constant, Normal, Uniform

from paddle3d.apis import manager
from paddle3d.models.layers.param_init import constant_init, reset_parameters
from paddle3d.models.layers.activation import build_activation
from paddle3d.models.voxel_encoders.pillar_encoder import build_norm_layer

__all__ = ['SecondBackbone', 'build_conv_layer']


# ==========================================
# Mish 激活函数
# ==========================================
class Mish(nn.Layer):
    def __init__(self):
        super(Mish, self).__init__()
    def forward(self, x):
        # 公式: x * tanh(softplus(x))
        return x * paddle.tanh(F.softplus(x))
        #return F.relu(x)


# ==========================================
# DACA: Density-Aware Coordinate Attention
# 解决稀疏点云中的"背景稀释"问题
# 使用有效密度计数代替固定的 H × W 进行池化归一化
# ==========================================
class DensityAwareCoordinateAttention(nn.Layer):
    """
    DACA: Density-Aware Coordinate Attention
    
    Theory: Instead of dividing by fixed geometric size (H × W),
    normalize using valid density — the count of non-empty pillars.
    
    Formula: pooled = sum(x_valid) / count(valid_pixels)
    """
    def __init__(self, inp, oup, reduction=32, activation="mish"):
        super(DensityAwareCoordinateAttention, self).__init__()
        
        mip = max(8, inp // reduction)

        # Shared transformation layers
        self.conv1 = nn.Conv2D(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2D(mip)
        self.act = build_activation(activation)

        # Separate attention heads for H and W
        self.conv_h = nn.Conv2D(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2D(mip, oup, kernel_size=1, stride=1, padding=0)
        
        # Epsilon to avoid division by zero
        self.eps = 1e-6

    def forward(self, x):
        identity = x
        n, c, h, w = x.shape
        
        # Step 1: Compute density mask (non-empty pillars)
        # mask: [B, 1, H, W], 1.0 for non-empty, 0.0 for empty
        mask = (x.sum(axis=1, keepdim=True) != 0).astype('float32')
        
        # Step 2: Density-aware pooling along W axis (H-pooling)
        # For each row, sum features and divide by count of valid pixels in that row
        # x_h: [B, C, H, 1]
        mask_h = mask.sum(axis=3, keepdim=True)  # [B, 1, H, 1] - valid count per row
        x_h = (x * mask).sum(axis=3, keepdim=True) / (mask_h + self.eps)
        
        # Step 3: Density-aware pooling along H axis (W-pooling)
        # For each column, sum features and divide by count of valid pixels in that column
        # x_w: [B, C, 1, W]
        mask_w = mask.sum(axis=2, keepdim=True)  # [B, 1, 1, W] - valid count per column
        x_w = (x * mask).sum(axis=2, keepdim=True) / (mask_w + self.eps)
        
        # Step 4: Transpose x_w for concatenation: [B, C, 1, W] -> [B, C, W, 1]
        x_w = x_w.transpose([0, 1, 3, 2])
        
        # Step 5: Concatenate and transform
        # y: [B, C, H+W, 1]
        y = paddle.concat([x_h, x_w], axis=2)
        y = self.act(self.bn1(self.conv1(y)))
        
        # Step 6: Split back to H and W components
        x_h, x_w = paddle.split(y, num_or_sections=[h, w], axis=2)
        x_w = x_w.transpose([0, 1, 3, 2])  # [B, mip, W, 1] -> [B, mip, 1, W]
        
        # Step 7: Generate attention weights via sigmoid
        a_h = F.sigmoid(self.conv_h(x_h))  # [B, C, H, 1]
        a_w = F.sigmoid(self.conv_w(x_w))  # [B, C, 1, W]
        
        # Step 8: Apply attention to identity (element-wise multiplication)
        out = identity * a_h * a_w
        
        return out


def build_conv_layer(in_channels,
                     out_channels,
                     kernel_size,
                     stride=1,
                     padding=0,
                     dilation=1,
                     groups=1,
                     bias=True,
                     distribution="uniform"):
    """Build convolution layer."""
    if distribution == "uniform":
        bound = 1 / math.sqrt(in_channels * kernel_size**2)
        param_attr = ParamAttr(initializer=Uniform(-bound, bound))
        bias_attr = False
        if bias:
            bias_attr = ParamAttr(initializer=Uniform(-bound, bound))
    else:
        fan_out = out_channels * kernel_size**2
        std = math.sqrt(2) / math.sqrt(fan_out)
        param_attr = ParamAttr(initializer=Normal(0, std))
        bias_attr = False
        if bias:
            bias_attr = ParamAttr(initializer=Constant(0.))

    conv_layer = nn.Conv2D(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
        weight_attr=param_attr,
        bias_attr=bias_attr)
    return conv_layer


@manager.BACKBONES.add_component
class SecondBackbone(nn.Layer):
    def __init__(self,
                 in_channels=128,
                 out_channels=[128, 128, 256],
                 layer_nums=[3, 5, 5],
                 downsample_strides=[2, 2, 2],
                 use_daca=True,
                 activation="mish"):
        super(SecondBackbone, self).__init__()
        assert len(downsample_strides) == len(layer_nums)
        assert len(out_channels) == len(layer_nums)

        self.downsample_strides = downsample_strides
        self.use_daca = use_daca  # Ablation switch for DACA
        self.activation = activation

        norm_cfg = dict(type='BatchNorm2D', eps=1e-3, momentum=0.01)
        in_filters = [in_channels, *out_channels[:-1]]
        blocks = []

        for i, layer_num in enumerate(layer_nums):
            block = [
                build_conv_layer(
                    in_filters[i],
                    out_channels[i],
                    3,
                    stride=downsample_strides[i],
                    padding=1,
                    bias=False),
                build_norm_layer(norm_cfg, out_channels[i]),
                build_activation(activation),
            ]
            for j in range(layer_num):
                block.append(
                    build_conv_layer(
                        out_channels[i],
                        out_channels[i],
                        3,
                        padding=1,
                        bias=False))
                block.append(build_norm_layer(norm_cfg, out_channels[i]))
                block.append(build_activation(activation))

            block = nn.Sequential(*block)
            blocks.append(block)

        self.blocks = nn.LayerList(blocks)
        
        # 创建 DACA (Density-Aware Coordinate Attention) 模块（仅当 use_daca=True）
        if self.use_daca:
            att_modules = []
            for i in range(len(out_channels)):
                att_modules.append(
                    DensityAwareCoordinateAttention(
                        out_channels[i], out_channels[i], activation=activation))
            self.att_modules = nn.LayerList(att_modules)
        else:
            self.att_modules = None  # 不创建任何模块，节省显存

    def forward(self, x):
        outs = []
        for i in range(len(self.blocks)):
            # 1. 通过原始的卷积 Block (带 Mish)
            x = self.blocks[i](x)
            
            # 2. 通过 DACA 模块（如果启用）
            if self.use_daca:
                x = self.att_modules[i](x)
            # else: 直接跳过 DACA，x 保持不变
            
            outs.append(x)
            
        return tuple(outs)

    def init_weights(self, pretrained=None):
        def _init_weights(m):
            if isinstance(m, (nn.Conv1D, nn.Conv2D)):
                reset_parameters(m)
            elif isinstance(m, (nn.BatchNorm1D, nn.BatchNorm2D)):
                constant_init(m.weight, value=1)
                constant_init(m.bias, value=0)

        self.apply(_init_weights)
