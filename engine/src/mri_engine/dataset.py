"""Feed scans to a model during training."""

import random

import h5py
import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from .masks import SPEEDS, make_mask, recorded_lines


class Slices(IterableDataset):
    """Yield (hidden-line k-space, mask, recorded lines, full image, volume maximum) slice by slice.

    The files are compressed so that reading one slice costs as much as reading all 18. We read
    whole files and shuffle slices across `mix` files at a time, instead of jumping between files.
    """

    def __init__(self, files, mix=6):
        self.files, self.mix, self.epoch = list(files), mix, 0

    def __iter__(self):
        worker = get_worker_info()
        index, count = (worker.id, worker.num_workers) if worker else (0, 1)
        files = list(self.files)
        random.Random(self.epoch).shuffle(files)  # same order in every worker, so no file is used twice
        rng = np.random.default_rng([self.epoch, index])
        files = files[index::count]
        for start in range(0, len(files), self.mix):
            scans = [self.read(f) for f in files[start : start + self.mix]]
            order = [(scan, i) for scan in scans for i in range(len(scan[0]))]
            rng.shuffle(order)
            for (kspace, full, recorded), i in order:
                # New random lines every time, so the model can't memorise one pattern.
                mask = make_mask(recorded, int(rng.choice(SPEEDS)), seed=int(rng.integers(2**31)))
                yield torch.from_numpy(kspace[i] * mask), mask, recorded, torch.from_numpy(full[i]), full.max()

    @staticmethod
    def read(path):
        with h5py.File(path) as scan:
            kspace, full = scan["kspace"][:], scan["reconstruction_rss"][:]
        return kspace, full, recorded_lines(kspace)
