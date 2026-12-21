"""VarNet: repairs k-space in rounds, checking against the real scanner data each time.

A small version of the end-to-end variational network (Sriram et al., 2020). Unlike the paper,
coil maps are estimated directly from the centre lines and are not refined by a network.
"""

import torch
from torch import nn

from .ops import coil_maps, rss, to_image, to_kspace
from .unet import Unet


class VarNet(nn.Module):
    def __init__(self, rounds=6, channels=12, depth=4):
        super().__init__()
        self.unets = nn.ModuleList([Unet(2, 2, channels, depth) for _ in range(rounds)])
        self.trust = nn.Parameter(torch.ones(rounds))  # how hard each round pulls back to the measured lines

    def forward(self, kspace, mask, recorded):
        scale = rss(to_image(kspace)).amax((1, 2))[:, None, None, None]
        measured = kspace / scale
        maps = coil_maps(measured, mask)
        mask, recorded = mask[:, None, None, :], recorded[:, None, None, :]

        current = measured
        for unet, trust in zip(self.unets, self.trust):
            # 1. Physics: move measured lines back towards what the scanner recorded.
            disagreement = (current - measured) * mask
            # 2. AI: merge the coils into one image, predict a correction, split it back to the coils.
            image = (to_image(current) * maps.conj()).sum(1)
            x = torch.stack([image.real, image.imag], 1)
            std = x.std((1, 2, 3), keepdim=True)
            fix = unet(x / std) * std
            fix = to_kspace(torch.complex(fix[:, 0], fix[:, 1])[:, None] * maps)
            # A full scan never records the outer lines either, so don't invent them.
            current = current - trust * disagreement + fix * recorded
        return rss(to_image(current)) * scale[:, 0]
