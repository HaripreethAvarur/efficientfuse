"""EfficientFuse: measure which grouping of fused GPU operations uses the least energy.

Importing the package does not load PyTorch; GPU code is imported only by commands that run it.
"""

__version__ = "0.3.0"

from .api import PreparationError, prepare

__all__ = ["PreparationError", "prepare"]
