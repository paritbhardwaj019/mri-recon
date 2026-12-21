"""Simulate faster MRI scans, rebuild the images and score them."""

from .masks import SPEEDS
from .reconstruct import Reconstruction, reconstruct

__all__ = ["SPEEDS", "Reconstruction", "reconstruct"]
