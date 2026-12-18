"""
SPDCN: Strip-based Predictor for Deformable Convolutional Networks
Complete model code - uses torchvision.ops.deform_conv2d

Dependencies: torch >= 1.9.0, torchvision >= 0.10.0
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
    Intuitionistic Fuzzy Channel Attention (IFCA)
    Computes for each channel: membership μ, non-membership ν, hesitancy π
    """
    def __init__(self, channels, reduction=4):
        super(IntuitionisticFuzzyChannelAttention, self).__init__()
        reduced_dim = max(1, channels // reduction)
        
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc1 = nn.Linear(channels, reduced_dim, bias=False)
        self.fc2_mu = nn.Linear(reduced_dim, channels, bias=False)
        self.fc2_nu = nn.Linear(reduced_dim, channels, bias=False)
        
        self.relu = nn.ReLU(inplace=True)
        
        # Learnable risk preference parameter η
        self.eta = nn.Parameter(torch.tensor(0.0), requires_grad=True)
    
    def forward(self, x):
        batch_size, channels = x.size(0), x.size(1)
        
        z_avg = self.avg_pool(x).view(batch_size, channels)
        z_max = self.max_pool(x).view(batch_size, channels)
        z = z_avg + z_max
        
        z_shared = self.relu(self.fc1(z))
        
        mu = torch.sigmoid(self.fc2_mu(z_shared))
        nu = torch.sigmoid(self.fc2_nu(z_shared))
        
        # Hesitancy π = 1 - μ - ν
        pi = F.relu(1.0 - mu - nu)
        
        # Fuzzy weight: w = μ + η * π
        eta_clamped = torch.sigmoid(self.eta)
        fuzzy_weight = mu + eta_clamped * pi
        
        fuzzy_weight = fuzzy_weight.view(batch_size, channels, 1, 1)
        
        return x * fuzzy_weight, pi.detach()


class F_MDCM(nn.Module):
    """
    Fuzzy-enhanced Multi-scale Dilated Context Module
    Splits channels into four groups, processed by 1×1, 3×3, 5×5, 7×7 convolutions respectively
    """
    def __init__(self, in_channels, out_channels):
        super(F_MDCM, self).__init__()
        
        assert in_channels % 4 == 0, "in_channels must be divisible by 4"
        assert out_channels % 4 == 0, "out_channels must be divisible by 4"
        
        in_per_branch = in_channels // 4
        out_per_branch = out_channels // 4
        
        self.branch1 = nn.Conv2d(in_per_branch, out_per_branch, kernel_size=1)
        self.branch2 = nn.Conv2d(in_per_branch, out_per_branch, kernel_size=3, padding=1)
        self.branch3 = nn.Conv2d(in_per_branch, out_per_branch, kernel_size=5, padding=2)
        self.branch4 = nn.Conv2d(in_per_branch, out_per_branch, kernel_size=7, padding=3)

        self.fuzzy_attn = IntuitionisticFuzzyChannelAttention(out_channels)
        
        self.projection = nn.Conv2d(out_channels, out_channels, kernel_size=1)
    
    def forward(self, x):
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
    Improvements: modulation mask + residual connection + zero-initialized offsets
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
        
        self.weight = nn.Parameter(torch.Tensor(out_channels, in_channels // groups, kernel_size, kernel_size))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)
        
        # Direction-decoupled strip convolution (depthwise)
        self.conv_h = nn.Conv2d(in_channels, in_channels, kernel_size=(1, k_strip), 
                                padding=(0, k_strip // 2), groups=in_channels)
        self.conv_v = nn.Conv2d(in_channels, in_channels, kernel_size=(k_strip, 1), 
                                padding=(k_strip // 2, 0), groups=in_channels)
        
        offset_channels = 2 * kernel_size * kernel_size
        self.offset_conv = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, offset_channels, kernel_size=1)
        )
        
        # Modulation mask prediction (DeformableConv v2)
        mask_channels = kernel_size * kernel_size
        self.mask_conv = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, mask_channels, kernel_size=1),
            nn.Sigmoid()
        )
        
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
        # Zero-initialized offsets: degenerates to standard convolution at training start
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
        
        if self.use_residual:
            output = output + identity
        else:
            output = output + self.residual_proj(identity)
        
        return output, offsets


# ============================================================================
# 3. SPDCN Full Network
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
        
        self.initial_conv = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True)
        )
        
        # Encoder channels: 64, 128, 256, 512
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
        
        self.bottleneck = F_MDCM(self.encoder_dims[-1], base_channels*16)
        
        # Decoder channels: 512, 256, 128, 64
        self.decoder_dims = [base_channels*8, base_channels*4, base_channels*2, base_channels]
        self.decoders = nn.ModuleList()
        
        in_dim = base_channels*16
        for i, out_dim in enumerate(self.decoder_dims):
            if i == 0:
                self.decoders.append(DecoderBlock(in_dim, out_dim, k_strip=k_strip))
            else:
                skip_dim = self.encoder_dims[-i]
                self.decoders.append(DecoderBlock(out_dim + skip_dim, out_dim, k_strip=k_strip))
            in_dim = out_dim
        
        self.output_conv = nn.Conv2d(base_channels, num_classes, kernel_size=1)
    
    def forward(self, x):
        hesitancy_maps = []
        offsets_list = []
        skip_features = []
        
        x = self.initial_conv(x)
        
        for i, (encoder, pool) in enumerate(zip(self.encoders, self.pools)):
            x, hes_map = encoder(x)
            hesitancy_maps.append(hes_map)
            
            if i < len(self.encoders) - 1:
                skip_features.append(x)
            
            x = pool(x)
        
        x, hes_map = self.bottleneck(x)
        hesitancy_maps.append(hes_map)
        
        for i, decoder in enumerate(self.decoders):
            if i > 0:
                skip = skip_features[-i]
                x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
                x = torch.cat([x, skip], dim=1)
            
            x, offsets = decoder(x)
            offsets_list.append(offsets)
        
        seg_map = self.output_conv(x)
        
        return seg_map, hesitancy_maps, offsets_list


# ============================================================================
# 4. Model Builder Function
# ============================================================================

def build_spdcn(in_channels: int = 3, base_channels: int = 32, num_classes: int = 1) -> SPDCN:
    return SPDCN(in_channels, base_channels, num_classes)


# ============================================================================
# 5. Unit Test
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("SPDCN Model Test")
    print("=" * 60)
    
    model = build_spdcn(in_channels=3, base_channels=32)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params: {total_params / 1e6:.2f}M")
    print(f"Trainable params: {trainable_params / 1e6:.2f}M")
    
    x = torch.randn(2, 3, 256, 256)
    seg_map, hes_maps, offsets_list = model(x)
    
    print(f"\nInput shape: {x.shape}")
    print(f"Output seg map: {seg_map.shape}")
    print(f"Number of hesitancy maps: {len(hes_maps)}")
    print(f"Number of offsets: {len(offsets_list)}")
    
    print("\nTest passed! Model runs correctly.")