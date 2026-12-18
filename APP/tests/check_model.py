"""Jalankan dari root: python3 APP/tests/check_model.py. Bobot sintetis untuk tes saja."""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from config import CONTEXT_SIZE
from models.classifier import Classifier, extract_pixel_contexts
from processing.features import FeatureExtractor

image = np.zeros((32, 32, 3), dtype=np.uint8)
features = FeatureExtractor().extract(image)
assert features.shape == image.shape and not features.any()
contexts = extract_pixel_contexts(features)
assert contexts.shape == (32 * 32, CONTEXT_SIZE ** 2 * 3)
with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / 'test_only.npz'
    np.savez(path, w1=np.zeros((CONTEXT_SIZE ** 2 * 3, 1), dtype=np.float32),
             b1=np.zeros(1, dtype=np.float32), w2=np.zeros((1, 1), dtype=np.float32),
             b2=np.zeros(1, dtype=np.float32), w3=np.zeros((1, 3), dtype=np.float32),
             b3=np.zeros(3, dtype=np.float32))
    labels, confidence = Classifier(path).predict(features[:1, :2], batch_size=1)
    assert labels.shape == (1, 2) and not labels.any()
    assert np.allclose(confidence, 1 / 3)
# Verifikasi forward dengan definisi skalar dan backward via finite differences.
from common.source_loader import load_source
from config import MODEL_SOURCE_PATH
module = load_source(MODEL_SOURCE_PATH, {'Activation': MODEL_SOURCE_PATH.parent / 'Activation.py'})
model = module.NeuralNetwork(2, 2, (3,))
x = np.array([[1.0, 0.5], [0.2, 1.0]], dtype=np.float32)
y = np.array([[1, 0], [0, 1]], dtype=np.float32)
w = model.params['w1']
expected = np.array([[sum(float(a) * float(w[i, j]) for i, a in enumerate(row))
                      for j in range(w.shape[1])] for row in x])
np.testing.assert_allclose(model._multiply(x, w), expected, atol=1e-6)
# Tile Metal parsial: dimensi tidak habis dibagi 16.
rng = np.random.default_rng(15)
a = rng.normal(size=(19, 23)).astype(np.float32)
b = rng.normal(size=(23, 17)).astype(np.float32)
reference = np.array([[sum(float(a[r, k]) * float(b[k, c]) for k in range(23))
                       for c in range(17)] for r in range(19)])
np.testing.assert_allclose(model._multiply(a, b), reference, atol=1e-5)
np.testing.assert_allclose(model.forward(x, cache=False), model.forward(x), atol=1e-6)
weights = np.array([1.0, 2.0], dtype=np.float32)
def loss():
    return -np.sum(y * np.log(model.forward(x)) * weights[:, None]) / len(x)
for key, index in [('w1', (0, 0)), ('w2', (0, 0)), ('b1', (0,)), ('b2', (0,))]:
    original = model.params[key][index].copy()
    epsilon = 1e-3
    model.params[key][index] = original + epsilon
    plus = loss()
    model.params[key][index] = original - epsilon
    minus = loss()
    model.params[key][index] = original
    saved = {k: v.copy() for k, v in model.params.items()}
    model.forward(x)
    model.backward(x, y, 0.01, pixel_weight=weights, weight_decoy=0)
    actual = (original - model.params[key][index]) / 0.01
    np.testing.assert_allclose(actual, (plus - minus) / (2 * epsilon), atol=2e-4)
    model.params = saved
assert model.forward(np.zeros((8192, 2), dtype=np.float32)).shape == (8192, 2)
assert 'torch' not in sys.modules and 'mlx.core' in sys.modules
print('LULUS: FE, konteks, checkpoint NPZ, inferensi MLX, dan gradien.')
