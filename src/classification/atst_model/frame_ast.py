"""ATST-Frame encoder (Li et al., 2024, IEEE/ACM TASLP, arXiv:2306.04186).

Copied from https://github.com/Audio-WestlakeU/audiossl (MIT licence, see LICENSE):
``audiossl/methods/atstframe/audio_transformer.py`` and ``audiossl/modules/transformer.py``.
Only what inference needs is kept; the changes are

* ``PatchEmbed_v2`` uses ``reshape``/``permute`` instead of ``einops.Rearrange`` (same order,
  ``b c (h p1) (w p2) -> b (w h) (p1 p2 c)``), so einops is not a dependency,
* masking for pre-training, prompts, the CNN patch embedding and positional-encoding
  interpolation are removed (the pretrained base model uses none of them),
* ``get_intermediate_layers`` returns the list of normalised block outputs instead of
  concatenating them.

Parameter names are unchanged, so the teacher encoder of the official checkpoint loads with
``load_state_dict(strict=True)``.
"""

from __future__ import annotations

import math
from functools import partial

import torch
import torch.nn.functional as F
from torch import nn


def trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0):
    def norm_cdf(x):
        return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0

    with torch.no_grad():
        lower = norm_cdf((a - mean) / std)
        upper = norm_cdf((b - mean) / std)
        tensor.uniform_(2 * lower - 1, 2 * upper - 1)
        tensor.erfinv_()
        tensor.mul_(std * math.sqrt(2.0))
        tensor.add_(mean)
        tensor.clamp_(min=a, max=b)
        return tensor


def drop_path(x, drop_prob: float = 0.0, training: bool = False):
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    return x.div(keep_prob) * random_tensor


class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, mask):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        x = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            dropout_p=self.attn_drop.p if self.training else 0.0,
            scale=self.scale,
        )
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x, None


def get_attention_mask(x, length):
    batch_size, max_len, _ = x.shape
    length = length.to(x.device).clamp(min=1)
    if bool((length >= max_len).all()):
        return None
    # True = keep, False = mask out; broadcasts (B, 1, 1, max_len) inside SDPA.
    return (torch.arange(max_len, device=x.device)[None, :] < length[:, None])[:, None, None, :]


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, qkv_bias=False, qk_scale=None, drop=0.0, attn_drop=0.0,
                 drop_path=0.0, act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
                              attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=act_layer, drop=drop)

    def forward(self, x, length=None):
        mask_att = get_attention_mask(x, length) if length is not None else None
        y, _ = self.attn(self.norm1(x), mask_att)
        x = x + self.drop_path(y)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class PatchEmbed_v2(nn.Module):
    def __init__(self, patch_height=64, patch_width=4, embed_dim=768, input_dim=1):
        super().__init__()
        self.patch_height = patch_height
        self.patch_width = patch_width
        self.patch_embed = nn.Linear(patch_height * patch_width * input_dim, embed_dim)

    def forward(self, melspec, length=None):
        height = melspec.shape[2] - melspec.shape[2] % self.patch_height
        width = melspec.shape[3] - melspec.shape[3] % self.patch_width
        b, c = melspec.shape[:2]
        h, w = height // self.patch_height, width // self.patch_width
        # einops: 'b c (h p1) (w p2) -> b (w h) (p1 p2 c)'
        patch = (
            melspec[:, :, :height, :width]
            .reshape(b, c, h, self.patch_height, w, self.patch_width)
            .permute(0, 4, 2, 3, 5, 1)
            .reshape(b, w * h, self.patch_height * self.patch_width * c)
        )
        patch_embed = self.patch_embed(patch)
        if length is not None:
            patch_length = (height // self.patch_height) * ((length - length % self.patch_width) // self.patch_width)
        else:
            patch_length = None
        return patch, patch_embed, patch_length


class FrameAST(nn.Module):
    def __init__(self, spec_h=64, spec_w=1001, patch_w=16, patch_h=16, embed_dim=768, depth=12, num_heads=12,
                 mlp_ratio=4.0, qkv_bias=False, qk_scale=None, drop_rate=0.0, attn_drop_rate=0.0,
                 drop_path_rate=0.1, norm_layer=nn.LayerNorm):
        super().__init__()
        self.num_features = self.embed_dim = embed_dim
        self.spec_w = spec_w
        self.spec_h = spec_h
        self.patch_w = patch_w
        self.patch_h = patch_h
        self.patch_embed = PatchEmbed_v2(patch_h, patch_w, embed_dim)
        self.mask_embed = nn.Parameter(torch.zeros(1, 1, self.embed_dim))  # pre-training only
        num_patches = (spec_h // patch_h) * (spec_w // patch_w)
        self.num_patches = num_patches
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([
            Block(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                  drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer)
            for i in range(depth)
        ])
        self.norm_frame = norm_layer(embed_dim)
        trunc_normal_(self.pos_embed, std=0.02)
        trunc_normal_(self.mask_embed, std=0.02)

    def prepare_tokens(self, x, length):
        _, x, patch_length = self.patch_embed(x, length)
        B, T, _ = x.shape
        x = x + self.pos_embed[:, 1 : T + 1, :].expand(B, -1, -1)  # pos_type="cut"
        return self.pos_drop(x), patch_length

    def get_intermediate_layers(self, x, length, n=1):
        """Normalised outputs of the last ``n`` blocks, each ``(batch, frames, dim)``."""
        x, patch_length = self.prepare_tokens(x, length)
        output = []
        for i, blk in enumerate(self.blocks):
            x = blk(x, patch_length)
            if len(self.blocks) - i <= n:
                output.append(self.norm_frame(x))
        return output, patch_length


def FrameAST_small(patch_h=64, patch_w=4, **kwargs):
    return FrameAST(patch_h=patch_h, patch_w=patch_w, embed_dim=384, depth=12, num_heads=6, qkv_bias=False,
                    norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)


def FrameAST_base(patch_h=64, patch_w=4, **kwargs):
    return FrameAST(patch_h=patch_h, patch_w=patch_w, embed_dim=768, depth=12, num_heads=12, qkv_bias=False,
                    norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
