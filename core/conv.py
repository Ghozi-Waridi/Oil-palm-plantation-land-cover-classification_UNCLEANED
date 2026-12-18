"""Konvolusi depthwise 3×3: rumus terlihat, array disimpan sebagai NumPy."""

import numpy as np

KERNEL_SMOOTH = np.array(((21, 31, 21), (31, 48, 31), (21, 31, 21)), dtype=np.float32) / 256.0


def static_conv(x, kernel=None):
    x = np.asarray(x, dtype=np.float32)
    kernel = KERNEL_SMOOTH if kernel is None else np.asarray(kernel, dtype=np.float32)
    
    _, height, width = x.shape
    padded = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    output = np.zeros_like(x)

    for ky in range(3):
        for kx in range(3):
            output += padded[:, ky:ky + height, kx:kx + width] * kernel[ky, kx]
            
    return np.maximum(output, 0)
