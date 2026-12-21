"""The one entry point: scan file in, rebuilt images and scores out."""

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np

from .fft import combine_coils, kspace_to_image
from .masks import make_mask, recorded_lines
from .metrics import score


METHODS = ("zero_filled", "compressed_sensing", "unet", "varnet")
CHECKPOINTS = Path(os.environ.get("MRI_CHECKPOINTS", "checkpoints"))


@dataclass(frozen=True)
class Reconstruction:
    full: np.ndarray  # image from the full scan, [slice, height, width]
    fast: np.ndarray  # image rebuilt from the kept lines only
    error: np.ndarray  # absolute difference between the two
    mask: np.ndarray  # True for each phase line that was kept
    kept_lines: int
    recorded_lines: int
    metrics: dict[str, float]  # psnr, ssim, nmse
    speed: int
    method: str
    seed: int


def reconstruct(path, speed, method="zero_filled", seed=0):
    """Simulate a `speed`x faster scan from a raw .h5 file, rebuild it and score it."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}, expected one of {METHODS}")

    with h5py.File(path, "r") as scan:
        kspace = scan["kspace"][:]
        full = scan["reconstruction_rss"][:]

    recorded = recorded_lines(kspace)
    mask = make_mask(recorded, speed, seed)
    hidden = kspace * mask

    if method == "zero_filled":
        # Leave the hidden lines at zero and transform as usual: the baseline to beat.
        fast = combine_coils(kspace_to_image(hidden))
    else:
        fast = _rebuild(method, hidden, mask, recorded)

    return Reconstruction(
        full=full,
        fast=fast,
        error=np.abs(full - fast),
        mask=mask,
        kept_lines=int(mask.sum()),
        recorded_lines=int(recorded.sum()),
        metrics=score(full, fast),
        speed=speed,
        method=method,
        seed=seed,
    )


def device():
    import torch

    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


@lru_cache(maxsize=2)
def load_model(checkpoint):
    import torch

    from .models import build

    saved = torch.load(checkpoint, map_location=device(), weights_only=True)
    model = build(saved["config"]).to(device()).eval()
    model.load_state_dict(saved["model"])
    return model


def _rebuild(method, kspace, mask, recorded):
    # PyTorch is imported only here, so the no-AI path stays quick to start.
    import torch

    from .compressed_sensing import compressed_sensing

    run = compressed_sensing if method == "compressed_sensing" else load_model(CHECKPOINTS / f"{method}.pt")
    to = lambda array: torch.from_numpy(array).to(device())
    slices = []
    with torch.no_grad():
        for part in np.array_split(kspace, range(6, len(kspace), 6)):
            repeat = (len(part), 1)
            slices.append(run(to(part), to(np.tile(mask, repeat)), to(np.tile(recorded, repeat))).cpu().numpy())
    return np.concatenate(slices)
