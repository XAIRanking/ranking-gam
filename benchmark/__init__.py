"""Hyperparameter benchmark of RankingGAM on the LTR datasets."""
import os

# Limit of the Apple GPU allocator (fraction of its recommended working set, about 5.5 GB on a 24 GB Mac): beyond it a
# trial fails with a RuntimeError instead of pushing the machine into swap. Must be set before torch is imported.
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.3")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.2")
