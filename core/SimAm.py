

import numpy as np


def simam(x, lam=1e-4):
    x = np.asarray(x, dtype=np.float32)

    if x.ndim != 3 or x.shape[0] != 3 or min(x.shape[1:]) < 1 or not np.isfinite(x).all():
        raise ValueError('Input harus CHW RGB finite')
    
    if not np.isfinite(lam) or lam <= 0:
        raise ValueError('lam harus finite positif')
    
    n = max(x.shape[1] * x.shape[2] - 1, 1)

    mean = np.mean(x, axis=(1, 2), keepdims=True)

    deviation_squared = (x - mean) ** 2

    variance = np.sum(deviation_squared, axis=(1, 2), keepdims=True) / n

    energy_inverse = deviation_squared / (4 * (variance + lam)) + 0.5
    
    return x / (1 + np.exp(-energy_inverse))
