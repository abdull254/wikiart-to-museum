"""
ArtFusionNet in PyTorch, re-implemented from the paper (no official PyTorch code exists):

  "ArtFusionNet", Scientific Reports (2025), https://doi.org/10.1038/s41598-025-20087-6
  Authors' MATLAB code: https://doi.org/10.5281/zenodo.16906622 (not used here; see the notes below)

What the paper specifies and this file follows
  - CNN branch: ResNet-50 with dilated convolutions and a pyramid pooling module (PPM). The pooled maps
    are upsampled and concatenated with the original feature map.
  - Feature-to-token step: 1x1 conv to reduce channels, split into non-overlapping P x P patches,
    flatten into tokens, add positional encodings.
  - Transformer branch: multi-head self-attention + FFN layers, residuals, layer norm.
  - Adaptive Fusion Module (AFM): CNN and Transformer features aligned to one width and combined with a
    learned, channel-attention fusion weight (SE-style, softmax over the two branches); a learnable
    scale-weighted sum (alpha_s) aggregates the multi-scale CNN features.
  - Head: two fully connected layers with a non-linearity, dropout 0.3, softmax over K styles.
  - Image-only, 224 x 224 input.

What the paper does NOT specify (choices made here, all fixed before any museum scoring)
  - Which ResNet stages are dilated -> `output_stride` 16 (layer4 dilated, 14 x 14 map) by default;
    8 (layers 3 and 4 dilated, 28 x 28) is available but is roughly 3x the compute.
  - PPM bins -> (1, 2, 3, 6) as in PSPNet; 512 channels per bin.
  - Patch size, token width, depth, heads -> patches chosen so there are always 14 x 14 = 196 tokens;
    width 512, 4 layers, 8 heads, FFN 2048, learnable positional encodings, mean-pooled tokens.
  - Which "scales" alpha_s weights -> the original map and the four PPM bins (5 scales).
  - The paper also describes contrastive pre-training and a multi-task loss (segmentation, texture) but
    does not say they were used in the reported runs, and there are no segmentation / texture labels
    here, so only the classification loss is used.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class PPM(nn.Module):
    """Pyramid pooling: pool to each bin size, 1x1 conv, upsample, concatenate with the input."""

    def __init__(self, c_in, c_bin=512, bins=(1, 2, 3, 6)):
        super().__init__()
        self.bins = bins
        self.stages = nn.ModuleList([
            nn.Sequential(nn.AdaptiveAvgPool2d(b), nn.Conv2d(c_in, c_bin, 1, bias=False),
                          nn.BatchNorm2d(c_bin), nn.ReLU(inplace=True)) for b in bins])
        self.c_out = c_in + len(bins) * c_bin

    def forward(self, x):
        h, w = x.shape[-2:]
        pooled = [s(x) for s in self.stages]                       # small maps, one per bin
        up = [F.interpolate(p, (h, w), mode="bilinear", align_corners=False) for p in pooled]
        return torch.cat([x] + up, 1), pooled


class AFM(nn.Module):
    """Adaptive Fusion Module: per-channel softmax weights over the CNN and Transformer vectors."""

    def __init__(self, d, reduction=4):
        super().__init__()
        self.att = nn.Sequential(nn.Linear(2 * d, 2 * d // reduction), nn.ReLU(inplace=True),
                                 nn.Linear(2 * d // reduction, 2 * d))
        self.norm = nn.LayerNorm(d)

    def forward(self, f_cnn, f_tr):
        w = self.att(torch.cat([f_cnn, f_tr], 1)).view(-1, 2, f_cnn.shape[1]).softmax(1)   # W_fusion
        return self.norm(w[:, 0] * f_cnn + w[:, 1] * f_tr), w


class ArtFusionNet(nn.Module):
    def __init__(self, n_classes, pretrained=True, output_stride=16, d=512, depth=4, heads=8,
                 ffn=2048, ppm_bins=(1, 2, 3, 6), ppm_channels=512, dropout=0.3, img_size=224, tokens_side=14):
        super().__init__()
        assert output_stride in (8, 16)
        dil = [False, False, True] if output_stride == 16 else [False, True, True]
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        r = models.resnet50(weights=weights, replace_stride_with_dilation=dil)
        self.backbone = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4)

        self.ppm = PPM(2048, ppm_channels, ppm_bins)
        feat_side = img_size // output_stride                       # 14 (OS16) or 28 (OS8) at 224 px
        assert feat_side % tokens_side == 0
        self.patch = feat_side // tokens_side                        # P = 1 (OS16) or 2 (OS8)

        # feature-to-token: 1x1 channel reduction, then non-overlapping P x P patches -> tokens
        self.reduce = nn.Sequential(nn.Conv2d(self.ppm.c_out, d, 1, bias=False), nn.BatchNorm2d(d), nn.ReLU(inplace=True))
        self.to_tokens = nn.Conv2d(d, d, self.patch, stride=self.patch) if self.patch > 1 else nn.Identity()
        self.pos = nn.Parameter(torch.zeros(1, tokens_side * tokens_side, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d, heads, ffn, dropout=0.1, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.tr_norm = nn.LayerNorm(d)

        # multi-scale CNN vector: the original map + each PPM bin, each projected to d, weighted by alpha_s
        self.scale_proj = nn.ModuleList([nn.Linear(2048, d)] + [nn.Linear(ppm_channels, d) for _ in ppm_bins])
        self.alpha = nn.Parameter(torch.zeros(len(ppm_bins) + 1))
        self.afm = AFM(d)
        self.head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d // 2, n_classes))

    def forward(self, x, return_parts=False):
        f = self.backbone(x)                                         # B x 2048 x H x W
        g, pooled = self.ppm(f)                                      # B x 4096 x H x W

        t = self.to_tokens(self.reduce(g)).flatten(2).transpose(1, 2) + self.pos   # B x 196 x d
        f_tr = self.tr_norm(self.transformer(t)).mean(1)             # B x d

        scales = [f.mean((2, 3))] + [p.mean((2, 3)) for p in pooled]
        a = self.alpha.softmax(0)
        f_cnn = sum(a[i] * proj(s) for i, (proj, s) in enumerate(zip(self.scale_proj, scales)))

        fused, w = self.afm(f_cnn, f_tr)
        logits = self.head(fused)
        if return_parts:
            return logits, dict(alpha=a.detach(), fusion_weight=w.detach().mean(0))
        return logits


def build_artfusionnet(n_classes, pretrained=True, **kw):
    return ArtFusionNet(n_classes, pretrained=pretrained, **kw)


if __name__ == "__main__":   # quick shape / size check: python src/artfusionnet.py
    from torch.utils.flop_counter import FlopCounterMode
    for os_ in (16, 8):
        m = build_artfusionnet(6, pretrained=False, output_stride=os_).eval()
        x = torch.randn(1, 3, 224, 224)
        with FlopCounterMode(display=False) as fc:
            y = m(x)
        print(f"output_stride {os_}: logits {tuple(y.shape)}, params {sum(p.numel() for p in m.parameters()) / 1e6:.1f} M, "
              f"{fc.get_total_flops() / 2e9:.1f} GMACs per 224 px image")
    r = models.resnet50(num_classes=6).eval()
    with FlopCounterMode(display=False) as fc:
        r(torch.randn(1, 3, 224, 224))
    print(f"ResNet-50 baseline: params {sum(p.numel() for p in r.parameters()) / 1e6:.1f} M, "
          f"{fc.get_total_flops() / 2e9:.1f} GMACs")
