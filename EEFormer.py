"""Edge Enhance Former. Feature maps use NCHW; linear projections act on channels."""

import torch
from torch import nn
from torch.nn import functional as F


def _apply_to_channels(x, layer):
    return layer(x.movedim(1, -1)).movedim(-1, 1)


class SelfEnhancement(nn.Module):
    """Each path projects first, then normalizes channels at each pixel."""

    def __init__(self, channels, width):
        super().__init__()
        self.content = nn.Sequential(nn.Linear(channels, width), nn.LayerNorm(width))
        self.local = nn.Sequential(nn.Linear(channels, width), nn.LayerNorm(width))
        self.dwconv = nn.Conv2d(width, width, 3, padding=1, groups=width)

    def forward(self, x):
        content = _apply_to_channels(x, self.content)
        gate = self.dwconv(_apply_to_channels(x, self.local))
        return content * gate


class CSAtten(nn.Module):
    """Two sets of 49 joint queries attend to opposite, full-resolution streams."""

    def __init__(self, channels, edge_width, num_heads=8):
        super().__init__()
        if channels % num_heads:
            raise ValueError("The visual width must be divisible by the number of heads.")
        self.num_heads = num_heads
        self.grid = (7, 7)
        self.query = nn.Linear(channels + edge_width, 2 * channels)
        self.kv_edge = nn.Linear(edge_width, 2 * channels)
        self.kv_visual = nn.Linear(channels, 2 * channels)

    def _heads(self, tokens):
        b, n, c = tokens.shape
        return tokens.reshape(b, n, self.num_heads, c // self.num_heads).transpose(1, 2)

    def _attend(self, q, kv, size):
        k, v = kv.chunk(2, dim=-1)
        message = F.scaled_dot_product_attention(self._heads(q), self._heads(k), self._heads(v))
        message = message.transpose(2, 3).reshape(q.size(0), q.size(-1), *self.grid)
        return F.interpolate(message, size=size, mode="bilinear", align_corners=False)

    def forward(self, visual, edge):
        size = visual.shape[-2:]
        joint = F.adaptive_avg_pool2d(torch.cat((visual, edge), dim=1), self.grid)
        q_f, q_e = self.query(joint.flatten(2).transpose(1, 2)).chunk(2, dim=-1)
        kv_e = self.kv_edge(edge.flatten(2).transpose(1, 2))
        kv_f = self.kv_visual(visual.flatten(2).transpose(1, 2))
        return self._attend(q_f, kv_e, size), self._attend(q_e, kv_f, size)


def _ffn(width):
    return nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))


class EEFormerLayer(nn.Module):
    def __init__(self, rgb_channels, dsm_channels=1, *, level=2, num_heads=8):
        super().__init__()
        if level < 1 or dsm_channels != 1:
            raise ValueError("Expected a positive level and one structural input channel.")
        self.level = level
        self.use_cross_modal = level > 1
        c = rgb_channels
        # LN on a single channel would discard the edge response at every pixel.
        e = 16
        self.self_enhance_rgb = SelfEnhancement(c, c)
        self.self_enhance_dsm = SelfEnhancement(1, e)
        if self.use_cross_modal:
            self.cs_atten = CSAtten(c, e, num_heads)
            self.edge_to_visual = nn.Conv2d(c, c, 1)
            self.visual_to_edge = nn.Conv2d(c, e, 1)
        self.fusion_proj_rgb = nn.Linear(3 * c + e if self.use_cross_modal else c + e, c)
        self.fusion_proj_dsm = nn.Linear(2 * e + 2 * c if self.use_cross_modal else e + c, 1)
        self.mlp_rgb = _ffn(c)
        self.mlp_dsm = _ffn(1)

    def forward(self, rgb_feat, dsm_feat):
        s_f = self.self_enhance_rgb(rgb_feat)
        s_e = self.self_enhance_dsm(dsm_feat)
        if self.use_cross_modal:
            c_f, c_e = self.cs_atten(s_f, s_e)
            r_f = s_f + self.edge_to_visual(c_f)
            r_e = s_e + self.visual_to_edge(c_e)
            f = torch.cat((s_f, c_f, s_e, r_f), dim=1)
            e = torch.cat((s_e, c_e, s_f, r_e), dim=1)
        else:
            f = torch.cat((s_f, s_e), dim=1)
            e = torch.cat((s_e, s_f), dim=1)
        b_f = rgb_feat + _apply_to_channels(f, self.fusion_proj_rgb)
        b_e = dsm_feat + _apply_to_channels(e, self.fusion_proj_dsm)
        return (
            b_f + _apply_to_channels(b_f, self.mlp_rgb),
            b_e + _apply_to_channels(b_e, self.mlp_dsm),
        )


class EEFormer(nn.Module):
    """Keep both states within a stage. The encoder adds its own outer skip."""

    def __init__(self, rgb_channels, dsm_channels=1, num_layers=2, *, level=2, num_heads=8):
        super().__init__()
        if num_layers < 1:
            raise ValueError("An EEFormer stage must contain at least one layer.")
        self.level = level
        self.num_layers = num_layers
        # Reuse the block within this scale: the next pass consumes O_E, so
        # the reverse attention parameters receive segmentation gradients.
        self.layer = EEFormerLayer(rgb_channels, dsm_channels, level=level, num_heads=num_heads)

    def forward(self, rgb_feat, dsm_feat):
        for _ in range(self.num_layers):
            rgb_feat, dsm_feat = self.layer(rgb_feat, dsm_feat)
        return rgb_feat
