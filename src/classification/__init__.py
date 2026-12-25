"""Recording-level classifiers of crackles, wheezes and rhonchi.

* :mod:`~src.classification.data` - recordings, labels, train / val / test split,
* :mod:`~src.classification.training` - the training recipe shared by every model,
* :mod:`~src.classification.evaluation` - stored runs, metrics, bootstrap, fusion,
* :mod:`~src.classification.mel_cnn` - mel-CNN / CRNN trained from scratch,
* :mod:`~src.classification.frozen` - pooling heads on pretrained encoders (BEATs, ATST-Frame,
  OPERA-CT, Audio-JEPA), :mod:`~src.classification.vram` - GPU buffers for them,
* :mod:`~src.classification.classic` - hand-crafted features and classical models.
"""
