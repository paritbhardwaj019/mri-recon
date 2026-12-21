"""Move between k-space (the raw scanner signal) and images."""

import numpy as np

IMAGE_AXES = (-2, -1)  # (frequency, phase)


def image_to_kspace(image):
    # MRI stores the k-space centre (overall brightness and contrast) in the middle of the
    # array, but NumPy expects it at index 0, hence the shifts. "ortho" keeps total energy equal.
    shifted = np.fft.ifftshift(image, axes=IMAGE_AXES)
    return np.fft.fftshift(np.fft.fft2(shifted, axes=IMAGE_AXES, norm="ortho"), axes=IMAGE_AXES)


def kspace_to_image(kspace):
    shifted = np.fft.ifftshift(kspace, axes=IMAGE_AXES)
    return np.fft.fftshift(np.fft.ifft2(shifted, axes=IMAGE_AXES, norm="ortho"), axes=IMAGE_AXES)


def combine_coils(coil_images, coil_axis=-3):
    """Root-sum-of-squares (RSS): each coil sees the area near it best, so merge them all."""
    return np.sqrt((np.abs(coil_images) ** 2).sum(axis=coil_axis))
