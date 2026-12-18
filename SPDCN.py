"""
SPDCN: Strip-based Predictor for Deformable Convolutional Networks
完整模型代码 - 使用 torchvision.ops.deform_conv2d

依赖: torch >= 1.9.0, torchvision >= 0.10.0
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import deform_conv2d
import math


# ============================================================================
# 1. F-MDCM: Fuzzy-enhanced Multi-scale Dilated Context Module
# ============================================================================

class IntuitionisticFuzzyChannelAttention(nn.Module):
    """
    直觉模糊通道注意力 (IFCA)
    为每个通道计算: 隶属度μ、非隶属度ν、犹豫度π
    """
    def __init__(self, channels, reduction=4):
        super(IntuitionisticFuzzyChannelAttention, self).__init__()
        reduced_dim = max(1, channels // reduction)
        
        # 全局平均池化
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        # 全局最大池化
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        # 共享MLP
        self.fc1 = nn.Linear(channels, reduced_dim, bias=False)
        self.fc2_mu = nn.Linear(reduced_dim, channels, bias=False)
        self.fc2_nu = nn.Linear(reduced_dim, channels, bias=False)
        
        self.relu = nn.ReLU(inplace=True)
        
        # 可学习的风险偏好参数 η
        self.eta = nn.Parameter(torch.tensor(0.0), requires_grad=True)
    
    def forward(self, x):
        batch_size, channels = x.size(0), x.size(1)
        
        # 1. 全局池化
        z_avg = self.avg_pool(x).view(batch_size, channels)  # [B, C]
        z_max = self.max_pool(x).view(batch_size, channels)  # [B, C]
        z = z_avg + z_max
        
        # 2. 共享MLP: [B, C] -> [B, C//4]
        z_shared = self.relu(self.fc1(z))
        
        # 3. 计算隶属度 μ 和非隶属度 ν
        mu = torch.sigmoid(self.fc2_mu(z_shared))  # [B, C]
        nu = torch.sigmoid(self.fc2_nu(z_shared))  # [B, C]
        
        # 4. 犹豫度 π = 1 - μ - ν
        pi = F.relu(1.0 - mu - nu)
        
        # 5. 模糊权重: w = μ + η * π
        eta_clamped = torch.sigmoid(self.eta)
        fuzzy_weight = mu + eta_clamped * pi
        
        # 6. 重塑并广播
        fuzzy_weight = fuzzy_weight.view(batch_size, channels, 1, 1)
        
        return x * fuzzy_weight, pi.detach()


class F_MDCM(nn.Module):
    """
    Fuzzy-enhanced Multi-scale Dilated Context Module
    沿通道维度切分为四份，分别用 1×1、3×3、5×5、7×7 卷积处理
    """
    def __init__(self, in_channels, out_channels):
        super(F_MDCM, self).__init__()
        
        # 确保 in/out_channels 能被4整除
        assert in_channels % 4 == 0, "in_channels must be divisible by 4"
        assert out_channels % 4 == 0, "out_channels must be divisible by 4"
        
        in_per_branch = in_channels // 4
        out_per_branch = out_channels // 4
        
        # 四个分支：不同卷积核处理各自的通道分组
        self.branch1 = nn.Conv2d(in_per_branch, out_per_branch, kernel_size=1)                      # 1×1
        self.branch2 = nn.Conv2d(in_per_branch, out_per_branch, kernel_size=3, padding=1)           # 3×3
        self.branch3 = nn.Conv2d(in_per_branch, out_per_branch, kernel_size=5, padding=2)           # 5×5
        self.branch4 = nn.Conv2d(in_per_branch, out_per_branch, kernel_size=7, padding=3)           # 7×7

        # 直觉模糊通道注意力
        self.fuzzy_attn = IntuitionisticFuzzyChannelAttention(out_channels)
        
        # 1x1 投影层
        self.projection = nn.Conv2d(out_channels, out_channels, kernel_size=1)
    
    def forward(self, x):
        # 沿通道维度切分为四份
        x1, x2, x3, x4 = torch.chunk(x, 4, dim=1)
        
        b1 = self.branch1(x1)
        b2 = self.branch2(x2)
        b3 = self.branch3(x3)
        b4 = self.branch4(x4)
        
        cat_feat = torch.cat([b1, b2, b3, b4], dim=1)
        
        attn_feat, hesitancy_map = self.fuzzy_attn(cat_feat)
        out = self.projection(attn_feat)
        
        return out, hesitancy_map


# ============================================================================
# 2. ADADC: Adaptive Direction-Aware Deformable Convolution
# ============================================================================

class ADADC(nn.Module):
    """
    Adaptive Direction-Aware Deformable Convolution
    改进: 调制掩码 + 残差连接 + 偏移零初始化
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, 
                 dilation=1, groups=1, bias=True, k_strip=5):
        super(ADADC, self).__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.k_strip = k_strip
        self.use_residual = (in_channels == out_channels and stride == 1)
        
        # 可变形卷积的权重
        self.weight = nn.Parameter(torch.Tensor(out_channels, in_channels // groups, kernel_size, kernel_size))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)
        
        # Offset预测子网络
        # 方向解耦条状卷积 (使用 depthwise 卷积)
        self.conv_h = nn.Conv2d(in_channels, in_channels, kernel_size=(1, k_strip), 
                                padding=(0, k_strip // 2), groups=in_channels)
        self.conv_v = nn.Conv2d(in_channels, in_channels, kernel_size=(k_strip, 1), 
                                padding=(k_strip // 2, 0), groups=in_channels)
        
        # 偏移预测
        offset_channels = 2 * kernel_size * kernel_size
        self.offset_conv = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, offset_channels, kernel_size=1)
        )
        
        # 调制掩码预测 (DeformableConv v2)
        mask_channels = kernel_size * kernel_size
        self.mask_conv = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, mask_channels, kernel_size=1),
            nn.Sigmoid()
        )
        
        # 残差投影 (当 in != out 或 stride != 1 时对齐维度)
        if not self.use_residual:
            self.residual_proj = nn.Conv2d(in_channels, out_channels, kernel_size=1, 
                                           stride=stride, bias=False)
        
        self.reset_parameters()
    
    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)
        # 偏移量零初始化：训练初期退化为标准卷积
        nn.init.zeros_(self.offset_conv[-1].weight)
        nn.init.zeros_(self.offset_conv[-1].bias)
    
    def forward(self, x):
        identity = x
        
        f_h = self.conv_h(x)
        f_v = self.conv_v(x)
        f_strip = f_h + f_v
        
        offsets = self.offset_conv(f_strip)
        mask = self.mask_conv(f_strip)
        
        output = deform_conv2d(
            input=x,
            offset=offsets,
            weight=self.weight,
            bias=self.bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            mask=mask
        )
        
        # 残差连接
        if self.use_residual:
            output = output + identity
        else:
            output = output + self.residual_proj(identity)
        
        return output, offsets


# ============================================================================
# 3. SPDCN 完整网络
# ============================================================================

class DecoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, k_strip=5):
        super(DecoderBlock, self).__init__()
        self.adadc = ADADC(in_channels, out_channels, kernel_size=3, padding=1, k_strip=k_strip)
    
    def forward(self, x):
        return self.adadc(x)


class SPDCN(nn.Module):
    """
    SPDCN: Strip-based Predictor for Deformable Convolutional Networks
    """
    def __init__(self, in_channels=3, base_channels=64, num_classes=1, k_strip=5):
        super(SPDCN, self).__init__()
        
        self.base_channels = base_channels
        
        # ---- Encoder ----
        self.initial_conv = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True)
        )
        
        # 编码器通道: 64, 128, 256, 512
        self.encoder_dims = [base_channels, base_channels*2, base_channels*4, base_channels*8]
        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()
        
        in_dim = base_channels
        for i, out_dim in enumerate(self.encoder_dims):
            self.encoders.append(F_MDCM(in_dim, out_dim))
            if i < len(self.encoder_dims) - 1:
                self.pools.append(nn.MaxPool2d(2))
            else:
                self.pools.append(nn.Identity())
            in_dim = out_dim
        
        # ---- Bottleneck ----
        self.bottleneck = F_MDCM(self.encoder_dims[-1], base_channels*16)
        
        # ---- Decoder ----
        # 解码器通道: 512, 256, 128, 64
        self.decoder_dims = [base_channels*8, base_channels*4, base_channels*2, base_channels]
        self.decoders = nn.ModuleList()
        
        in_dim = base_channels*16
        for i, out_dim in enumerate(self.decoder_dims):
            # 第一个decoder块: 输入来自bottleneck (无skip)
            # 后续decoder块: 上采样后拼接对应的skip特征
            if i == 0:
                self.decoders.append(DecoderBlock(in_dim, out_dim, k_strip=k_strip))
            else:
                # 拼接维度: 上采样后的out_dim + skip的encoder输出
                skip_dim = self.encoder_dims[-i]  # encoder_dims[-1]是512, [-2]是256, ...
                self.decoders.append(DecoderBlock(out_dim + skip_dim, out_dim, k_strip=k_strip))
            in_dim = out_dim
        
        # ---- 输出层 ----
        self.output_conv = nn.Conv2d(base_channels, num_classes, kernel_size=1)
    
    def forward(self, x):
        hesitancy_maps = []
        offsets_list = []
        skip_features = []
        
        # ---- Encoder ----
        x = self.initial_conv(x)
        
        for i, (encoder, pool) in enumerate(zip(self.encoders, self.pools)):
            x, hes_map = encoder(x)
            hesitancy_maps.append(hes_map)
            
            if i < len(self.encoders) - 1:
                skip_features.append(x)
            
            x = pool(x)
        
        # ---- Bottleneck ----
        x, hes_map = self.bottleneck(x)
        hesitancy_maps.append(hes_map)
        
        # ---- Decoder ----
        for i, decoder in enumerate(self.decoders):
            if i > 0:
                # 上采样到对应skip特征的大小
                skip = skip_features[-i]
                x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
                x = torch.cat([x, skip], dim=1)
            
            x, offsets = decoder(x)
            offsets_list.append(offsets)
        
        # ---- 输出 ----
        seg_map = self.output_conv(x)
        
        return seg_map, hesitancy_maps, offsets_list


# ============================================================================
# 4. 模型构建函数
# ============================================================================

def build_spdcn(in_channels: int = 3, base_channels: int = 32, num_classes: int = 1) -> SPDCN:
    return SPDCN(in_channels, base_channels, num_classes)


# ============================================================================
# 5. 单元测试
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("SPDCN 模型测试")
    print("=" * 60)
    
    # 创建模型
    model = build_spdcn(in_channels=3, base_channels=32)
    
    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数量: {total_params / 1e6:.2f}M")
    print(f"可训练参数量: {trainable_params / 1e6:.2f}M")
    
    # 前向传播测试
    x = torch.randn(2, 3, 256, 256)
    seg_map, hes_maps, offsets_list = model(x)
    
    print(f"\n输入形状: {x.shape}")
    print(f"输出分割图: {seg_map.shape}")
    print(f"犹豫度图数量: {len(hes_maps)}")
    print(f"偏移量数量: {len(offsets_list)}")
    
    print("\n测试通过! 模型可正常运行。")