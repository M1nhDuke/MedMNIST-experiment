"""The five MONAI models, each buildable in 2D or 3D and adapted for 28 px inputs."""
from functools import partial

import torch
import torch.nn.functional as F
from monai.networks.nets import ViT, DenseNet121, EfficientNetBN, resnet18
from monai.networks.blocks import ResidualUnit
from monai.networks.layers import Conv
from torch import nn

MODELS = ("resnet18", "densenet121", "efficientnet_b0", "vit", "unet")


class UNetClassifier(nn.Module):
    """3-level U-Net built from MONAI ResidualUnits; the full-resolution decoder output is pooled into a linear head."""

    def __init__(self, spatial_dims, in_channels, num_classes, channels=(32, 64, 128, 256)):
        super().__init__()
        ru = partial(ResidualUnit, spatial_dims, subunits=2, norm="batch")
        c = channels
        self.enc = nn.ModuleList([ru(in_channels, c[0])] + [ru(c[i], c[i + 1], strides=2) for i in range(3)])
        self.dec = nn.ModuleList([ru(c[i + 1] + c[i], c[i]) for i in reversed(range(3))])
        self.head = nn.Linear(c[0], num_classes)

    def forward(self, x):
        skips = []
        for block in self.enc:
            x = block(x)
            skips.append(x)
        skips.pop()  # the bottleneck is x itself
        for block in self.dec:
            s = skips.pop()
            # interpolate to the skip's size: odd sizes (7 -> 4 -> 7) rule out a fixed 2x upsample
            x = block(torch.cat([F.interpolate(x, size=s.shape[2:]), s], dim=1))
        return self.head(x.mean(dim=tuple(range(2, x.ndim))))


class _ViTLogits(nn.Module):
    """MONAI's ViT returns (logits, hidden_states); keep the logits."""

    def __init__(self, vit):
        super().__init__()
        self.vit = vit

    def forward(self, x):
        return self.vit(x)[0]


def build(name, spatial_dims, in_channels, num_classes, img_size=28):
    sd, c, k = spatial_dims, in_channels, num_classes
    conv = Conv[Conv.CONV, sd]
    if name == "resnet18":
        return resnet18(spatial_dims=sd, n_input_channels=c, num_classes=k,
                        conv1_t_size=3, conv1_t_stride=1, no_max_pool=True)
    if name == "densenet121":
        m = DenseNet121(spatial_dims=sd, in_channels=c, out_channels=k)
        m.features.conv0 = conv(c, 64, kernel_size=3, stride=1, padding=1, bias=False)
        m.features.pool0 = nn.Identity()
        return m
    if name == "efficientnet_b0":
        m = EfficientNetBN("efficientnet-b0", pretrained=False, spatial_dims=sd, in_channels=c, num_classes=k)
        m._conv_stem.stride = (1,) * sd
        m._conv_stem_padding = (nn.ConstantPad2d if sd == 2 else nn.ConstantPad3d)(1, 0.0)
        return m
    if name == "vit":
        return _ViTLogits(ViT(in_channels=c, img_size=img_size, patch_size=4, hidden_size=192, mlp_dim=768,
                              num_layers=6, num_heads=3, classification=True, num_classes=k,
                              post_activation=None, spatial_dims=sd))
    if name == "unet":
        return UNetClassifier(sd, c, k)
    raise ValueError(f"unknown model {name!r}, choose from {MODELS}")
