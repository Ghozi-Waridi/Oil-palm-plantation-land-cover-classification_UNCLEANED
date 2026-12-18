"""Neural network MLX dengan dua atau tiga hidden layer."""

import math
from pathlib import Path

import mlx.core as mx
import numpy as np

from Activation import Activation


class NeuralNetwork:
    def __init__(self, input_dim, num_classes, hidden_dims=(523, 256)):
        if len(hidden_dims) not in (2, 3):
            raise ValueError("hidden_dims harus berisi dua atau tiga ukuran hidden layer")
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.hidden_dims = tuple(hidden_dims)
        self.n_layers = len(self.hidden_dims) + 1
        mx.random.seed(42)
        sizes = (input_dim, *self.hidden_dims, num_classes)
        self.params = {}
        for layer in range(1, self.n_layers + 1):
            self.params[f"w{layer}"] = mx.random.normal(
                (sizes[layer - 1], sizes[layer]),
                loc=0.0,
                scale=math.sqrt(2.0 / sizes[layer - 1]),
            )
            self.params[f"b{layer}"] = mx.zeros((sizes[layer],))
        self.cache = {}

    def forward(self, x):
        self.cache = {}
        output = x
        for layer in range(1, self.n_layers):
            z = mx.matmul(output, self.params[f"w{layer}"]) + self.params[f"b{layer}"]
            self.cache[f"z{layer}"] = z
            output = Activation.relu(z)
            self.cache[f"a{layer}"] = output
        logits = mx.matmul(output, self.params[f"w{self.n_layers}"]) + self.params[f"b{self.n_layers}"]
        self.cache["v"] = logits
        self.cache["y_out"] = Activation.softmax(logits)
        return self.cache["y_out"]

    def backward(self, x, y, learning_rate, weight_decoy=1e-4):
        count = x.shape[0]
        gradient = self.cache["y_out"] - y
        dw, db = {}, {}
        for layer in range(self.n_layers, 0, -1):

            previous = x if layer == 1 else self.cache[f"a{layer - 1}"]
            dw[f"w{layer}"] = mx.matmul(previous.T, gradient) / count
            db[f"b{layer}"] = mx.sum(gradient, axis=0) / count

            if layer > 1:
                gradient = mx.matmul(gradient, self.params[f"w{layer}"].T)
                gradient *= Activation.relu_derivative(self.cache[f"z{layer - 1}"])

        for layer in range(1, self.n_layers + 1):
            key = f"w{layer}"
            self.params[key] -= learning_rate * (dw[key] + weight_decoy * self.params[key])
            self.params[f"b{layer}"] -= learning_rate * db[f"b{layer}"]
            
        mx.eval(*self.params.values())

    def save_weights(self, filepath):
        path = Path(filepath).with_suffix(".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **{key: np.array(value) for key, value in self.params.items()})

    def load_weights(self, filepath):

        path = Path(filepath).with_suffix(".npz")

        if not path.exists():
            return False
        try:
            with np.load(path, allow_pickle=False) as weights:
                if set(weights.files) != set(self.params) or any(
                    weights[key].shape != value.shape for key, value in self.params.items()
                ):
                    return False
                self.params = {key: mx.array(weights[key]) for key in self.params}
            mx.eval(*self.params.values())
            return True
        except (OSError, ValueError):
            return False
