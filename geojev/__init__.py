"""GeoJeV: training-free evidence acquisition for ultra-high-resolution
remote-sensing VQA, driven by one shared spatial probability distribution.

Importing the package fixes two global settings that the released results
depend on: gradients are disabled everywhere and the torch RNG is seeded.
"""
from PIL import Image
import torch

__version__ = "0.1.0"

torch.set_grad_enabled(False)
torch.manual_seed(1234)

# Benchmark images reach 650 MP; lift PIL's decompression-bomb guard.
Image.MAX_IMAGE_PIXELS = 1_000_000_000

from .search import GeoJeVSearch  # noqa: E402

__all__ = ["GeoJeVSearch", "__version__"]
