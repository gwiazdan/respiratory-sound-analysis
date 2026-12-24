# MIT License
#
# Copyright (c) 2026 audio-embeddings contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Standalone PyTorch ViT-Base matching the student encoder of ``ltuncay/Audio-JEPA-base``.

Ported without ``transformers`` or ``timm`` dependencies; adds batched ``padding_mask`` support
in scaled dot-product attention so variable-length recordings can be processed in one GPU pass.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_sincos2d_pos_embed(
    grid_size: tuple[int, int],
    dim: int,
    temperature: float = 10000.0,
) -> torch.Tensor:
    """2D sin-cos positional embedding ``(H * W, dim)`` matching ``timm.layers.build_sincos2d_pos_embed``."""
    h, w = grid_size
    if dim % 4 != 0:
        raise ValueError(f"dim must be divisible by 4, got {dim}")
    omega = torch.arange(dim // 4, dtype=torch.float32) / (dim / 4.0)
    omega = 1.0 / (temperature**omega)
    grid_y, grid_x = torch.meshgrid(
        torch.arange(h, dtype=torch.float32),
        torch.arange(w, dtype=torch.float32),
        indexing="ij",
    )
    out_y = grid_y.reshape(-1, 1) * omega.reshape(1, -1)
    out_x = grid_x.reshape(-1, 1) * omega.reshape(1, -1)
    return torch.cat([out_y.sin(), out_x.sin(), out_y.cos(), out_x.cos()], dim=1)


class DropPath(nn.Module):
    """Stochastic depth per sample."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep_prob).div_(keep_prob)
        return x * mask


class PatchEmbed(nn.Module):
    """2D patch projection ``(B, 1, F, T) -> (B, (F/pF)*(T/pT), D)`` in row-major ``(freq, time)`` order."""

    def __init__(
        self,
        img_size: tuple[int, int] = (128, 256),
        patch_size: tuple[int, int] = (16, 16),
        in_chans: int = 1,
        embed_dim: int = 768,
    ) -> None:
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = (img_size[0] // patch_size[0], img_size[1] // patch_size[1])
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)  # (B, D, F_grid, T_grid)
        return x.flatten(2).transpose(1, 2)  # (B, F_grid * T_grid, D)


class Attention(nn.Module):
    """Multi-head self-attention with optional key padding mask."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 12,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(
        self, x: torch.Tensor, padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn_mask = None if padding_mask is None else ~padding_mask[:, None, None, :]
        x = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.attn_drop.p if self.training else 0.0,
            scale=self.scale,
        )
        x = x.transpose(1, 2).reshape(b, n, c)
        return self.proj_drop(self.proj(x))


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, drop: float = 0.0) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop2(self.fc2(self.drop1(self.act(self.fc1(x)))))


class Block(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.drop_path1 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), drop=drop)
        self.drop_path2 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(
        self, x: torch.Tensor, padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        x = x + self.drop_path1(self.attn(self.norm1(x), padding_mask=padding_mask))
        x = x + self.drop_path2(self.mlp(self.norm2(x)))
        return x


class AudioJepaViT(nn.Module):
    """ViT-Base student encoder of ``ltuncay/Audio-JEPA-base``."""

    def __init__(
        self,
        img_size: tuple[int, int] = (128, 256),
        patch_size: tuple[int, int] = (16, 16),
        in_chans: int = 1,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
        )
        self.grid_size = self.patch_embed.grid_size  # (8, 16)
        self.num_patches = self.patch_embed.num_patches  # 128
        pos_embed = build_sincos2d_pos_embed(self.grid_size, embed_dim)
        self.register_buffer("pos_embed", pos_embed.unsqueeze(0))

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList(
            [
                Block(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[i],
                )
                for i in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        spectrogram: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode ``(B, 1, 128, 16*W)`` into ``(B, 8*W, 768)`` tokens."""
        freq_grid, max_time_grid = self.grid_size
        time_grid = spectrogram.shape[-1] // self.patch_embed.patch_size[1]
        if time_grid > max_time_grid:
            raise ValueError(
                f"Expected at most {max_time_grid} time patches, got {time_grid}."
            )
        x = self.patch_embed(spectrogram)
        if time_grid == max_time_grid:
            pos = self.pos_embed
        else:
            pos = self.pos_embed.reshape(1, freq_grid, max_time_grid, self.embed_dim)[
                :, :, :time_grid, :
            ].reshape(1, freq_grid * time_grid, self.embed_dim)
        x = x + pos.to(dtype=x.dtype)
        for block in self.blocks:
            x = block(x, padding_mask=padding_mask)
        return self.norm(x)
