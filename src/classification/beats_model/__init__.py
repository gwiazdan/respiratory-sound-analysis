"""BEATs (Chen et al., 2022) vendored from https://github.com/microsoft/unilm/tree/master/beats.

The three modules are copied unchanged except for relative imports; the code is MIT
licensed (see LICENSE in this folder). Pretrained weights are not stored in the repository:
see ``src.classification.beats.load_beats``.
"""

from .beats import BEATs, BEATsConfig

__all__ = ["BEATs", "BEATsConfig"]
