"""ATST-Frame (Li et al., 2024) encoder, trimmed copy of https://github.com/Audio-WestlakeU/audiossl.

The code is MIT licensed (see LICENSE in this folder); the pretrained checkpoint is CC BY 4.0
and is not stored in the repository: see ``src.classification.atst.load_atst_frame``.
"""

from .frame_ast import FrameAST, FrameAST_base, FrameAST_small

__all__ = ["FrameAST", "FrameAST_base", "FrameAST_small"]
