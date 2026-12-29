"""BGCR-Net with the original SWSL ResNet18 backbone and level=2 EEFormer.

Requirements: torch, timm, einops; transformers and BGE-small-zh-v1.5 for text.
Keep Network2.py, EEFormer.py, Edge_detection.py and SEKLoss.py together.

    from Network2 import BGCRNet, VisionOnly
    net = BGCRNet(text_model_name="/path/to/bge-small-zh-v1.5")  # 9 classes
    logits, details = net(images, input_ids, attention_mask)
    joint = BGCRNet(dlrsd_v4=True, text_model_name="/path/to/bge-small-zh-v1.5")
    visual = VisionOnly()  # DLRSD V4, 17 classes; no text modules
    visual_logits = visual(images)

Earlier level=1 models share the backbone but differ in attention, decoder and correction.
"""

from __future__ import annotations

import math

import timm
import torch
from einops import rearrange
from timm.layers import DropPath, trunc_normal_
from timm.models.resnet import BasicBlock
from torch import nn
from torch.nn import functional as F

if __package__:
    from .Edge_detection import build_edge_extractor
    from .EEFormer import EEFormer
else:
    from Edge_detection import build_edge_extractor
    from EEFormer import EEFormer


class ConvBNReLU(nn.Sequential):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        dilation=1,
        stride=1,
        norm_layer=nn.BatchNorm2d,
        bias=False,
    ):
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                bias=bias,
                dilation=dilation,
                stride=stride,
                padding=((stride - 1) + dilation * (kernel_size - 1)) // 2,
            ),
            norm_layer(out_channels),
            nn.ReLU6(),
        )


class ConvBN(nn.Sequential):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        dilation=1,
        stride=1,
        norm_layer=nn.BatchNorm2d,
        bias=False,
    ):
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                bias=bias,
                dilation=dilation,
                stride=stride,
                padding=((stride - 1) + dilation * (kernel_size - 1)) // 2,
            ),
            norm_layer(out_channels),
        )


class Conv(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, stride=1, bias=False):
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                bias=bias,
                dilation=dilation,
                stride=stride,
                padding=((stride - 1) + dilation * (kernel_size - 1)) // 2,
            )
        )


class SeparableConvBN(nn.Sequential):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        dilation=1,
        norm_layer=nn.BatchNorm2d,
    ):
        super().__init__(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size,
                stride=stride,
                dilation=dilation,
                padding=((stride - 1) + dilation * (kernel_size - 1)) // 2,
                groups=in_channels,
                bias=False,
            ),
            norm_layer(out_channels),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
        )


class Mlp(nn.Module):
    def __init__(
        self, in_features, hidden_features=None, out_features=None, act_layer=nn.ReLU6, drop=0.0
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Conv2d(in_features, hidden_features, 1, 1, 0, bias=True)
        self.act = act_layer()
        self.fc2 = nn.Conv2d(hidden_features, out_features, 1, 1, 0, bias=True)
        self.drop = nn.Dropout(drop, inplace=True)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class GlobalLocalAttention(nn.Module):
    def __init__(
        self, dim=256, num_heads=16, qkv_bias=False, window_size=8, relative_pos_embedding=True
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // self.num_heads
        self.scale = head_dim**-0.5
        self.ws = window_size

        self.qkv = Conv(dim, 3 * dim, kernel_size=1, bias=qkv_bias)
        self.local1 = ConvBN(dim, dim, kernel_size=3)
        self.local2 = ConvBN(dim, dim, kernel_size=1)
        self.proj = SeparableConvBN(dim, dim, kernel_size=window_size)

        self.attn_x = nn.AvgPool2d(
            kernel_size=(window_size, 1), stride=1, padding=(window_size // 2 - 1, 0)
        )
        self.attn_y = nn.AvgPool2d(
            kernel_size=(1, window_size), stride=1, padding=(0, window_size // 2 - 1)
        )

        self.relative_pos_embedding = relative_pos_embedding

        if self.relative_pos_embedding:
            # define a parameter table of relative position bias
            self.relative_position_bias_table = nn.Parameter(
                torch.zeros((2 * window_size - 1) * (2 * window_size - 1), num_heads)
            )  # 2*Wh-1 * 2*Ww-1, nH

            # get pair-wise relative position index for each token inside the window
            coords_h = torch.arange(self.ws)
            coords_w = torch.arange(self.ws)
            coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing="ij"))  # 2, Wh, Ww
            coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
            relative_coords = (
                coords_flatten[:, :, None] - coords_flatten[:, None, :]
            )  # 2, Wh*Ww, Wh*Ww
            relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # Wh*Ww, Wh*Ww, 2
            relative_coords[:, :, 0] += self.ws - 1  # shift to start from 0
            relative_coords[:, :, 1] += self.ws - 1
            relative_coords[:, :, 0] *= 2 * self.ws - 1
            relative_position_index = relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
            self.register_buffer("relative_position_index", relative_position_index)

            trunc_normal_(self.relative_position_bias_table, std=0.02)

    def pad(self, x, ps):
        h, w = x.shape[-2:]
        pad_h, pad_w = -h % ps, -w % ps
        if not (pad_h or pad_w):
            return x
        mode = "reflect" if pad_h < h and pad_w < w else "replicate"
        return F.pad(x, (0, pad_w, 0, pad_h), mode=mode)

    def pad_out(self, x):
        x = F.pad(x, pad=(0, 1, 0, 1), mode="reflect")
        return x

    def forward(self, x):
        H, W = x.shape[-2:]

        local = self.local2(x) + self.local1(x)

        x = self.pad(x, self.ws)
        _B, C, Hp, Wp = x.shape
        qkv = self.qkv(x)

        q, k, v = rearrange(
            qkv,
            "b (qkv h d) (hh ws1) (ww ws2) -> qkv (b hh ww) h (ws1 ws2) d",
            h=self.num_heads,
            d=C // self.num_heads,
            hh=Hp // self.ws,
            ww=Wp // self.ws,
            qkv=3,
            ws1=self.ws,
            ws2=self.ws,
        )

        dots = (q @ k.transpose(-2, -1)) * self.scale

        if self.relative_pos_embedding:
            relative_position_bias = self.relative_position_bias_table[
                self.relative_position_index.view(-1)
            ].view(self.ws * self.ws, self.ws * self.ws, -1)  # Wh*Ww,Wh*Ww,nH
            relative_position_bias = relative_position_bias.permute(
                2, 0, 1
            ).contiguous()  # nH, Wh*Ww, Wh*Ww
            dots += relative_position_bias.unsqueeze(0)

        attn = dots.softmax(dim=-1)
        attn = attn @ v

        attn = rearrange(
            attn,
            "(b hh ww) h (ws1 ws2) d -> b (h d) (hh ws1) (ww ws2)",
            h=self.num_heads,
            d=C // self.num_heads,
            hh=Hp // self.ws,
            ww=Wp // self.ws,
            ws1=self.ws,
            ws2=self.ws,
        )

        attn = attn[:, :, :H, :W]

        out = self.attn_x(F.pad(attn, pad=(0, 0, 0, 1), mode="reflect")) + self.attn_y(
            F.pad(attn, pad=(0, 1, 0, 0), mode="reflect")
        )

        out = out + local
        out = self.pad_out(out)
        out = self.proj(out)

        out = out[:, :, :H, :W]

        return out


class Block(nn.Module):
    def __init__(
        self,
        dim=256,
        num_heads=16,
        mlp_ratio=4.0,
        qkv_bias=False,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        act_layer=nn.ReLU6,
        norm_layer=nn.BatchNorm2d,
        window_size=8,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = GlobalLocalAttention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, window_size=window_size
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            out_features=dim,
            act_layer=act_layer,
            drop=drop,
        )
        self.norm2 = norm_layer(dim)

    def forward(self, x):

        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        return x


class WeightedSum(nn.Module):
    """Align the coarse GLTB output to the finer encoder skip before weighting."""

    def __init__(self, coarse, fine):
        super().__init__()
        self.align = nn.Conv2d(coarse, fine, 1, bias=False)
        self.weights = nn.Parameter(torch.ones(2))

    def forward(self, coarse, skip):
        aligned = F.interpolate(
            self.align(coarse), size=skip.shape[-2:], mode="bilinear", align_corners=False
        )
        weights = self.weights.softmax(dim=0)
        return weights[0] * aligned + weights[1] * skip


class FeatureRefinementHead(nn.Module):
    def __init__(self, decode_channels):
        super().__init__()
        self.post_conv = ConvBNReLU(decode_channels, decode_channels, kernel_size=3)

        self.pa = nn.Sequential(
            nn.Conv2d(
                decode_channels, decode_channels, kernel_size=3, padding=1, groups=decode_channels
            ),
            nn.Sigmoid(),
        )
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            Conv(decode_channels, decode_channels // 16, kernel_size=1),
            nn.ReLU6(),
            Conv(decode_channels // 16, decode_channels, kernel_size=1),
            nn.Sigmoid(),
        )

        self.shortcut = ConvBN(decode_channels, decode_channels, kernel_size=1)
        self.proj = SeparableConvBN(decode_channels, decode_channels, kernel_size=3)
        self.act = nn.ReLU6()

    def forward(self, x):
        x = self.post_conv(x)
        shortcut = self.shortcut(x)
        pa = self.pa(x) * x
        ca = self.ca(x) * x
        return self.act(self.proj(pa + ca) + shortcut)


class Decoder(nn.Module):
    """Two weighted skips produce Y1, the dense feature for CTRF, before the last GLTB."""

    def __init__(self, encoder_channels, dropout, num_classes):
        super().__init__()
        c1, c2, c3, c4 = encoder_channels
        self.b4 = Block(dim=c4, num_heads=8)
        self.p3 = WeightedSum(c4, c3)
        self.b3 = Block(dim=c3, num_heads=8)
        self.p2 = WeightedSum(c3, c2)
        self.align = nn.Conv2d(c2, c1, 1, bias=False)
        self.b2 = Block(dim=c1, num_heads=8)
        self.p1 = FeatureRefinementHead(c1)
        self.segmentation_head = nn.Sequential(
            ConvBNReLU(c1, c1), nn.Dropout2d(p=dropout), Conv(c1, num_classes, kernel_size=1)
        )

    def forward(self, skips, size):
        skip1, skip2, skip3, y3 = skips
        y2 = self.p3(self.b4(y3), skip3)
        dense = self.p2(self.b3(y2), skip2)
        fine = F.interpolate(
            self.align(dense), size=skip1.shape[-2:], mode="bilinear", align_corners=False
        )
        refined = self.p1(self.b2(fine + skip1))
        main = F.interpolate(
            self.segmentation_head(refined), size=size, mode="bilinear", align_corners=False
        )
        return main, dense


class UNetFormer(nn.Module):
    """SWSL ResNet18 at strides 4, 8, 16 and 32, with the original V4 width option."""

    def __init__(self, num_classes=9, *, dlrsd_v4=False, dropout=None):
        super().__init__()
        # Current timm name for the original swsl_resnet18 entry.
        self.backbone = timm.create_model(
            "resnet18.fb_swsl_ig1b_ft_in1k",
            features_only=True,
            output_stride=32,
            out_indices=(1, 2, 3, 4),
            pretrained=False,
        )
        if dlrsd_v4:
            for stage, c0, c in ((3, 128, 160), (4, 160, 208)):
                projection = nn.Sequential(
                    nn.Conv2d(c0, c, 1, stride=2, bias=False), nn.BatchNorm2d(c)
                )
                block = nn.Sequential(
                    BasicBlock(c0, c, stride=2, downsample=projection), BasicBlock(c, c)
                )
                setattr(self.backbone, f"layer{stage}", block)
                self.backbone.feature_info.info[stage]["num_chs"] = c
        widths = self.backbone.feature_info.channels()
        self.dense_channels = widths[1]
        if dropout is None:
            dropout = 0.2 if dlrsd_v4 else 0.1
        self.decoder = Decoder(widths, dropout, num_classes)
        self.feat_edgex = build_edge_extractor(dlrsd_v4)
        self.edge_projections = nn.ModuleList(nn.Conv2d(1, 1, 1) for _ in widths)
        # Stage repeats are independent of level, which switches CSAtten on.
        # Use at least two passes so O_E can condition the next semantic update.
        for i, (channels, depth, heads) in enumerate(zip(widths, (2, 2, 2, 3), (4, 4, 2, 2)), 1):
            self.add_module(
                f"MMFormer{i}", EEFormer(channels, num_layers=depth, num_heads=heads, level=2)
            )

    def forward(self, x, *, return_features=False):
        features = self.backbone(x)
        structural = self.feat_edgex(x)
        skips = []
        for i, (p_f, project) in enumerate(zip(features, self.edge_projections), 1):
            p_e = project(F.adaptive_avg_pool2d(structural, p_f.shape[-2:]))
            o_f = getattr(self, f"MMFormer{i}")(p_f, p_e)
            # Semantic encoder skip, then the decoder's separate addition of P_F.
            enhanced = o_f + p_f
            skips.append(enhanced + p_f)
        out, dense = self.decoder(skips, x.shape[-2:])
        if not return_features:
            return out
        # Only the existing auxiliary edge loss expects a quarter-resolution target.
        cue = F.avg_pool2d(structural.sigmoid(), 4, 4)
        return out, dense, cue


class VisionOnly(nn.Module):
    """Image-only model; state keys begin with model., or visual.model. in BGCRNet."""

    def __init__(self, num_classes=None, *, dlrsd_v4=True):
        super().__init__()
        if num_classes is None:
            num_classes = 17 if dlrsd_v4 else 9
        self.model = UNetFormer(num_classes=num_classes, dlrsd_v4=dlrsd_v4)

    def forward(self, image, *, return_features=False):
        return self.model(image, return_features=return_features)


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0, dropout: float = 0.05):
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")
        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad = False
        self.lora_a = nn.Linear(base.in_features, rank, bias=False)
        self.lora_b = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)
        self.dropout = nn.Dropout(dropout)
        self.scale = alpha / rank

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.base(value) + self.lora_b(self.lora_a(self.dropout(value))) * self.scale


class TaskTunableGeographicEncoder(nn.Module):
    """BGE-small with upper-layer Q/V LoRA and two MHSA blocks."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-zh-v1.5",
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.05,
        lora_layers: int = 4,
        adapter_dim: int = 512,
    ) -> None:
        super().__init__()
        from transformers import AutoModel

        self.model_name = model_name
        self.base = AutoModel.from_pretrained(model_name)
        for parameter in self.base.parameters():
            parameter.requires_grad = False
        hidden = int(self.base.config.hidden_size)
        layers = self.base.encoder.layer
        if lora_layers > len(layers):
            raise ValueError(f"Requested {lora_layers} LoRA layers, encoder has {len(layers)}")
        for layer in layers[-lora_layers:]:
            attention = layer.attention.self
            attention.query = LoRALinear(attention.query, lora_rank, lora_alpha, lora_dropout)
            attention.value = LoRALinear(attention.value, lora_rank, lora_alpha, lora_dropout)

        self.token_down = nn.Linear(hidden, adapter_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=adapter_dim,
            nhead=4,
            dim_feedforward=adapter_dim * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.token_adapter = nn.TransformerEncoder(
            encoder_layer, num_layers=2, enable_nested_tensor=False
        )
        self.pool_query = nn.Parameter(torch.zeros(adapter_dim))
        nn.init.normal_(self.pool_query, std=0.02)
        self.token_up = nn.Linear(adapter_dim, hidden)
        self.output_norm = nn.LayerNorm(hidden)
        self.output_dim = hidden

    def forward_tokens(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        token = self.base(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        adapted = self.token_adapter(
            self.token_down(token),
            src_key_padding_mask=~attention_mask.bool(),
        )
        return self.output_norm(token + self.token_up(adapted))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        token = self.forward_tokens(input_ids, attention_mask)
        adapted = self.token_down(token)
        score = torch.einsum("bld,d->bl", adapted, self.pool_query) / math.sqrt(adapted.shape[-1])
        score = score.masked_fill(~attention_mask.bool(), torch.finfo(score.dtype).min)
        return torch.einsum("bl,bld->bd", score.softmax(dim=1), token)

    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)


class CTRF(nn.Module):
    """Locally gate the conditioned feature, then predict a residual in logit space."""

    def __init__(
        self,
        visual_dim: int,
        text_dim: int = 512,
        num_classes: int = 9,
        num_geo_tokens: int = 8,
        num_heads: int = 8,
    ) -> None:
        super().__init__()
        self.interaction_dim = text_dim
        self.num_geo_tokens = num_geo_tokens
        self.residual_scale = 0.25
        self.geo_queries = nn.Parameter(torch.empty(num_geo_tokens, self.interaction_dim))
        nn.init.normal_(self.geo_queries, std=0.02)

        self.text_cross_attention = nn.MultiheadAttention(
            self.interaction_dim, num_heads, dropout=0.1, batch_first=True
        )
        self.text_norm1 = nn.LayerNorm(self.interaction_dim)
        self.text_norm2 = nn.LayerNorm(self.interaction_dim)
        self.text_ffn = nn.Sequential(
            nn.Linear(self.interaction_dim, self.interaction_dim * 4),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(self.interaction_dim * 4, self.interaction_dim),
        )

        self.presence_head = nn.Linear(self.interaction_dim, num_classes)
        self.text_projection = nn.Linear(text_dim, visual_dim)
        self.conditioned_norm = nn.LayerNorm(visual_dim)
        self.text_norm = nn.LayerNorm(visual_dim)
        self.depthwise = nn.Conv2d(visual_dim, visual_dim, 3, padding=1, groups=visual_dim)
        self.classifier = nn.Conv2d(visual_dim, num_classes, 1)
        nn.init.normal_(self.classifier.weight, std=1e-4)
        nn.init.zeros_(self.classifier.bias)

    def semantic_tokens(
        self,
        text_tokens: torch.Tensor,
        attention_mask: torch.Tensor,
        text_owner: torch.Tensor | None,
        batch_size: int,
    ) -> torch.Tensor:
        chunks = text_tokens.shape[0]
        queries = self.geo_queries.unsqueeze(0).expand(chunks, -1, -1)
        update = self.text_cross_attention(
            queries,
            text_tokens,
            text_tokens,
            key_padding_mask=~attention_mask.bool(),
            need_weights=False,
        )[0]
        queries = self.text_norm1(queries + update)
        queries = self.text_norm2(queries + self.text_ffn(queries))
        if text_owner is None:
            if chunks != batch_size:
                raise ValueError("text_owner is required when samples contain multiple chunks")
            return queries
        owner = text_owner.to(device=queries.device, dtype=torch.long)
        pooled = queries.new_zeros((batch_size, self.num_geo_tokens, self.interaction_dim))
        pooled.index_add_(0, owner, queries)
        counts = torch.bincount(owner, minlength=batch_size).to(queries.dtype).clamp_min_(1)
        return pooled / counts[:, None, None]

    def compute_gate(self, conditioned, text):
        """One cosine similarity per spatial location; text broadcasts over H and W."""
        with torch.autocast(device_type=conditioned.device.type, enabled=False):
            u = self.conditioned_norm(conditioned.float().movedim(1, -1))
            t = self.text_norm(text.float().movedim(1, -1))
            dot = (u * t).sum(dim=-1)
            denom = torch.linalg.vector_norm(u, dim=-1) * torch.linalg.vector_norm(t, dim=-1)
            return torch.sigmoid(dot / (denom + 1e-6)).unsqueeze(1)

    def forward(self, dense_feature, text_tokens, attention_mask, text_owner, batch_size):
        semantics = self.semantic_tokens(text_tokens, attention_mask, text_owner, batch_size)
        pooled = semantics.mean(dim=1)
        text = self.text_projection(pooled)[:, :, None, None]
        conditioned = dense_feature + dense_feature * text
        gate = self.compute_gate(conditioned, text)
        fused = dense_feature + self.residual_scale * (gate * conditioned)
        residual = self.classifier(self.depthwise(fused))
        return residual, semantics, self.presence_head(pooled), gate


class BGCRNet(nn.Module):
    """Image logits plus a gated residual from spatial and semantic tokens.

    input_ids and attention_mask have shape [chunks, length]. For multiple
    chunks per image pass text_owner[chunk] = image index. The fusion gate
    is one scalar per spatial position, shared over classes.
    """

    def __init__(
        self, num_classes=None, *, dlrsd_v4=False, text_model_name="BAAI/bge-small-zh-v1.5"
    ):
        super().__init__()
        if num_classes is None:
            num_classes = 17 if dlrsd_v4 else 9
        self.visual = VisionOnly(num_classes, dlrsd_v4=dlrsd_v4)
        self.text_encoder = TaskTunableGeographicEncoder(model_name=str(text_model_name))
        self.correction = CTRF(
            self.visual.model.dense_channels, self.text_encoder.output_dim, num_classes
        )

    def forward(
        self,
        image,
        input_ids=None,
        attention_mask=None,
        condition="own",
        text_owner=None,
        text_batch_size=None,
    ):
        base, dense, cue = self.visual(image, return_features=True)
        details = {"visual_base": base, "dense_feature": dense, "edge_cue": cue}
        if condition == "no_text" or input_ids is None:
            return base, {
                **details,
                "condition": "no_text",
                "text_active": False,
                "residual": torch.zeros_like(base),
            }
        if condition != "own":
            raise ValueError("Pass the desired tokens directly with condition='own'.")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        batch = len(image)
        if text_batch_size is not None and text_batch_size != batch:
            raise ValueError("text_batch_size must equal the number of images.")
        tokens = self.text_encoder.forward_tokens(input_ids, attention_mask)
        residual, semantics, presence, gate = self.correction(
            dense, tokens, attention_mask, text_owner, batch
        )
        residual = F.interpolate(residual, base.shape[-2:], mode="bilinear", align_corners=False)
        logits = base + residual
        return logits, {
            **details,
            "condition": condition,
            "text_active": True,
            "semantic_tokens": semantics,
            "residual_projection": presence,
            "residual": residual,
            "gate": gate,
            "interaction_dim": dense.size(1),
        }
