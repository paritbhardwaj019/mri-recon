"""Score a rebuilt volume against the full scan."""

import numpy as np
from skimage.metrics import structural_similarity


def score(full, fast):
    """Return PSNR (dB), SSIM and NMSE for [slice, height, width] volumes.

    fastMRI convention: PSNR and NMSE use the whole volume at once, SSIM is the mean over
    slices, and the data range is the maximum of the full-scan volume.
    Higher PSNR and SSIM are better; lower NMSE is better. Identical volumes give PSNR = inf.
    """
    full, fast = full.astype(np.float64), fast.astype(np.float64)
    data_range = full.max()
    squared_error = (full - fast) ** 2
    mse = squared_error.mean()
    return {
        "psnr": float(10 * np.log10(data_range**2 / mse)) if mse > 0 else float("inf"),
        "ssim": float(
            np.mean([structural_similarity(a, b, data_range=data_range) for a, b in zip(full, fast, strict=True)])
        ),
        "nmse": float(squared_error.sum() / (full**2).sum()),
    }
