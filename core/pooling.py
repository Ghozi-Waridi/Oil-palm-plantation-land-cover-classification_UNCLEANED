"""Pooling, random unpool indices, and unpooling with NumPy arrays."""

import random
import numpy as np


def max_pool2d(x):
    """Kernel 2×2, stride 2; discard odd border, same as default PyTorch pooling."""
    x = np.asarray(x)
    if x.ndim != 3 or x.shape[0] != 3 or min(x.shape[1:]) < 2:
        raise ValueError('Input pooling harus CHW RGB dengan ukuran >= 2')
    height, width = x.shape[1:]
    out_h, out_w = height // 2, width // 2
    return np.maximum.reduce((x[:, 0:2*out_h:2, 0:2*out_w:2],
                              x[:, 1:2*out_h:2, 0:2*out_w:2],
                              x[:, 0:2*out_h:2, 1:2*out_w:2],
                              x[:, 1:2*out_h:2, 1:2*out_w:2]))


def create_random_indices(x, output_size, rng=None):
    x = np.asarray(x)
    if x.ndim != 3 or len(output_size) != 2:
        raise ValueError('Input CHW dan output_size (H,W) diperlukan')
    channels, height, width = x.shape
    out_h, out_w = output_size
    if out_h not in (2 * height, 2 * height + 1) or out_w not in (2 * width, 2 * width + 1):
        raise ValueError('output_size tidak sesuai pooling 2x2')
    rng = random if rng is None else rng
    # Pertahankan urutan pemanggilan RNG agar hasil lama tetap sama.
    local = np.fromiter((rng.randrange(4) for _ in range(channels * height * width)),
                        dtype=np.int64, count=channels * height * width).reshape(x.shape)
    y = np.arange(height)[None, :, None]
    z = np.arange(width)[None, None, :]
    return (2 * y + local // 2) * out_w + 2 * z + local % 2


def max_unpool2d(x, indices, output_size):
    x, indices = np.asarray(x), np.asarray(indices)
    if x.ndim != 3 or indices.shape != x.shape or len(output_size) != 2:
        raise ValueError('Bentuk input, indices, atau output_size tidak valid')
    channels, height, width = x.shape
    out_h, out_w = output_size
    if out_h <= 0 or out_w <= 0 or np.any(indices < 0) or np.any(indices >= out_h * out_w):
        raise ValueError('Ukuran output atau indeks unpool di luar batas')
    output = np.zeros((channels, out_h, out_w), dtype=x.dtype)
    for c in range(channels):
        flat = output[c].reshape(-1)
        flat[indices[c].reshape(-1)] = x[c].reshape(-1)
    return output
