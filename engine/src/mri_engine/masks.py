"""Choose which k-space lines a faster scan would have recorded.

A scanner records one phase line at a time, so fewer lines means a shorter scan.
"""

import numpy as np

SPEEDS = (4, 8, 10)
CENTRE_SHARE = 0.32  # share of the kept lines spent on the k-space centre


def recorded_lines(kspace):
    """True for each phase line (last axis) the scanner recorded; the others are all zeros."""
    return np.any(kspace != 0, axis=tuple(range(kspace.ndim - 1)))


def make_mask(recorded, speed, seed=0):
    """Return True for each line to keep: recorded lines / speed, rounded."""
    if speed not in SPEEDS:
        raise ValueError(f"speed must be one of {SPEEDS}, got {speed!r}")

    # Count from recorded lines, not the array width: lines that were never
    # recorded took no scan time, so dropping them would not be a speed-up.
    keep = round(recorded.sum() / speed)

    # The centre holds most of the signal (overall shape and contrast), so keep it whole.
    centre_size = round(keep * CENTRE_SHARE)
    start = len(recorded) // 2 - centre_size // 2
    mask = np.zeros(len(recorded), dtype=bool)
    mask[start : start + centre_size] = True
    if np.any(mask & ~recorded):
        raise ValueError("the k-space centre was not fully recorded")

    # Random gaps turn the missing detail into noise-like blur instead of sharp ghost copies.
    others = np.flatnonzero(recorded & ~mask)
    rng = np.random.default_rng(seed)
    mask[rng.choice(others, size=keep - centre_size, replace=False)] = True
    return mask
