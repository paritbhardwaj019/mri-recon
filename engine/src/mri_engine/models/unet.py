"""U-Net: looks at the damaged image at several zoom levels and predicts a correction."""

import torch
from torch import nn

from .ops import rss, to_image


def block(inputs, outputs):
    layers = []
    for channels in (inputs, outputs):
        layers += [nn.Conv2d(channels, outputs, 3, padding=1, bias=False), nn.InstanceNorm2d(outputs), nn.LeakyReLU(0.2)]
    return nn.Sequential(*layers)


class Unet(nn.Module):
    def __init__(self, inputs, outputs, channels=32, depth=4):
        super().__init__()
        sizes = [channels * 2**i for i in range(depth + 1)]
        self.down = nn.ModuleList([block(a, b) for a, b in zip([inputs] + sizes[:-1], sizes)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(b, a, 2, stride=2) for a, b in zip(sizes, sizes[1:])])
        self.merge = nn.ModuleList([block(2 * a, a) for a in sizes[:-1]])
        self.final = nn.Conv2d(channels, outputs, 1)
        nn.init.zeros_(self.final.weight)  # start by changing nothing, then learn a correction
        nn.init.zeros_(self.final.bias)

    def forward(self, x):
        skips = []
        for i, down in enumerate(self.down):
            x = down(x if i == 0 else nn.functional.avg_pool2d(x, 2))
            skips.append(x)
        for i in reversed(range(len(self.up))):
            # Skip connections bring back the fine detail lost while zooming out.
            x = self.merge[i](torch.cat([self.up[i](x), skips[i]], 1))
        return self.final(x)


class ImageUnet(nn.Module):
    """Cleans the zero-filled image. It never looks at k-space, so nothing forces it to agree with the scanner."""

    def __init__(self, channels=32, depth=4):
        super().__init__()
        self.unet = Unet(1, 1, channels, depth)

    def forward(self, kspace, mask, recorded):
        image = rss(to_image(kspace))
        mean, std = image.mean((1, 2), keepdim=True), image.std((1, 2), keepdim=True)
        x = (image - mean) / std
        return (x + self.unet(x[:, None])[:, 0]) * std + mean
