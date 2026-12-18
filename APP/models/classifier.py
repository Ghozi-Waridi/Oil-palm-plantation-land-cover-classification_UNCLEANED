"""Inferensi model dengan rumus matriks eksplisit berbasis NumPy."""

import json
from pathlib import Path

import numpy as np

from config import CONTEXT_SIZE, INFERENCE_BATCH_SIZE, MODEL_PATH, MODEL_SOURCE_PATH, NUM_CLASSES
from common.source_loader import load_source
from errors.model_load_error import ModelLoadError


def extract_pixel_contexts(image, context_size=CONTEXT_SIZE):
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) == 0:
        raise ValueError('Feature map harus RGB tidak kosong')
    if type(context_size) is not int or context_size <= 0 or context_size % 2 == 0:
        raise ValueError('Ukuran konteks harus integer positif ganjil')
    pad = context_size // 2
    normalized = image.astype(np.float32) / 255.0
    padded = np.pad(normalized, ((pad, pad), (pad, pad), (0, 0)), mode='edge')
    windows = np.lib.stride_tricks.sliding_window_view(padded, (context_size, context_size), axis=(0, 1))
    return windows.transpose(0, 1, 3, 4, 2).reshape(-1, context_size * context_size * 3)


def _checkpoint_layout(path):
    if not path.is_file():
        raise ModelLoadError("Berkas bobot model tidak ditemukan. Periksa MODEL_PATH di config.py.")
    try:
        with np.load(path, allow_pickle=False) as weights:
            keys = set(weights.files)
            layers = sorted(
                int(key[1:]) for key in keys if key.startswith("w") and key[1:].isdigit()
            )
            expected = {f"{prefix}{layer}" for layer in layers for prefix in ("w", "b")}
            if not layers or layers != list(range(1, len(layers) + 1)) or keys != expected:
                raise ModelLoadError("Format bobot model tidak valid.")
            shapes = {key: weights[key].shape for key in keys}
            if any(not np.isfinite(weights[key]).all() for key in keys):
                raise ModelLoadError("Bobot model mengandung nilai tidak valid.")
    except (OSError, ValueError) as error:
        raise ModelLoadError("Berkas bobot model tidak dapat dibaca.") from error

    if len(layers) not in (3, 4) or len(shapes["w1"]) != 2 or shapes["w1"][0] != CONTEXT_SIZE ** 2 * 3:
        raise ModelLoadError("Arsitektur bobot tidak cocok dengan konteks model.")
    hidden = []
    previous = shapes["w1"][0]
    for layer in layers:
        weight, bias = shapes[f"w{layer}"], shapes[f"b{layer}"]
        if len(weight) != 2 or weight[0] != previous or bias != (weight[1],):
            raise ModelLoadError("Dimensi layer bobot tidak konsisten.")
        previous = weight[1]
        if layer != layers[-1]:
            hidden.append(previous)
    if previous != NUM_CLASSES:
        raise ModelLoadError("Jumlah kelas checkpoint tidak cocok.")
    return tuple(hidden)

class Classifier:
    def __init__(self, model_path=MODEL_PATH, model_source_path=MODEL_SOURCE_PATH):
        self.model_path = Path(model_path)
        hidden_dims = _checkpoint_layout(self.model_path)
        module = load_source(model_source_path)
        self.model = module.NeuralNetwork(CONTEXT_SIZE ** 2 * 3, NUM_CLASSES, hidden_dims)
        if not self.model.load_weights(self.model_path):
            raise ModelLoadError('Bobot  tidak sesuai arsitektur.')

    def predict(self, feature_map, batch_size=INFERENCE_BATCH_SIZE):
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError('batch_size harus integer positif')
        contexts = extract_pixel_contexts(feature_map)
        labels = np.empty(len(contexts), dtype=np.uint8)
        confidences = np.empty(len(contexts), dtype=np.float32)
        for start in range(0, len(contexts), batch_size):
            probabilities = self.model.forward(contexts[start:start + batch_size], cache=False)
            end = start + len(probabilities)
            labels[start:end] = np.argmax(probabilities, axis=1)
            confidences[start:end] = np.max(probabilities, axis=1)
        height, width = feature_map.shape[:2]
        return labels.reshape(height, width), confidences.reshape(height, width)
