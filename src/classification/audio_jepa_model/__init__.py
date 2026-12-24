"""Vendored minimal ViT-Base encoder from ``ltuncay/Audio-JEPA-base`` (MIT licence)."""

from .vit import AudioJepaViT, build_sincos2d_pos_embed

__all__ = ["AudioJepaViT", "build_sincos2d_pos_embed"]
