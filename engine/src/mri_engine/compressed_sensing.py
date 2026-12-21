"""Compressed sensing: the classical, non-AI way to rebuild from few lines.

Finds an image that agrees with the measured lines and has as few edges as possible
(total variation). No training, so it shows what the AI adds over a sensible older method.
"""

import torch

from .models.ops import coil_maps, rss, to_image, to_kspace


@torch.no_grad()
def compressed_sensing(kspace, mask, recorded, weight=0.01, steps=80, smooth=0.01):
    scale = rss(to_image(kspace)).amax((1, 2))[:, None, None, None]
    measured = kspace / scale
    maps = coil_maps(measured, mask)
    mask, recorded = mask[:, None, None, :], recorded[:, None, None, :]
    combine = lambda k: (to_image(k) * maps.conj()).sum(1)

    x = combine(measured)
    ahead, momentum = x, 1.0
    step = 1 / (1 + 8 * weight / smooth)  # largest step that is guaranteed not to diverge
    for _ in range(steps):
        gradient = combine((to_kspace(ahead[:, None] * maps) - measured) * mask)
        for axis in (1, 2):
            edge = torch.roll(ahead, -1, axis) - ahead
            edge = edge / (edge.real**2 + edge.imag**2 + smooth**2).sqrt()
            gradient = gradient + weight * (torch.roll(edge, 1, axis) - edge)
        new = ahead - step * gradient
        # FISTA momentum: reaches the answer in far fewer steps.
        following = (1 + (1 + 4 * momentum**2) ** 0.5) / 2
        ahead = new + (momentum - 1) / following * (new - x)
        x, momentum = new, following

    final = to_kspace(x[:, None] * maps) * recorded
    final = torch.where(mask, measured, final)  # always keep the lines the scanner measured
    return rss(to_image(final)) * scale[:, 0]
