"""PyTorch versions of the MRI maths, so gradients can flow through them on the GPU."""

import torch

AXES = (-2, -1)  # (frequency, phase)


def to_image(kspace):
    return torch.fft.fftshift(torch.fft.ifft2(torch.fft.ifftshift(kspace, dim=AXES), norm="ortho"), dim=AXES)


def to_kspace(image):
    return torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(image, dim=AXES), norm="ortho"), dim=AXES)


def rss(coil_images):
    """Root-sum-of-squares over the coil axis. The tiny constant keeps the gradient finite at zero."""
    return (coil_images.real**2 + coil_images.imag**2).sum(1).add(1e-12).sqrt()


def centre_lines(mask):
    """Keep only the unbroken run of lines around the k-space centre. mask is [batch, phase]."""
    mask, mid = mask.float(), mask.shape[-1] // 2
    right = mask[:, mid:].cumprod(-1)
    left = mask[:, :mid].flip(-1).cumprod(-1).flip(-1)
    return torch.cat([left, right], -1)


def coil_maps(kspace, mask):
    """Estimate how strongly each coil sees each pixel.

    Coil sensitivity changes slowly across the head, so the fully sampled centre is enough to estimate it.
    """
    blurry = to_image(kspace * centre_lines(mask)[:, None, None, :])
    return blurry / rss(blurry)[:, None]
