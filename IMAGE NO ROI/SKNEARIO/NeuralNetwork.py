"""Jaringan saraf dengan rumus perkalian eksplisit pada kernel MLX Metal.

Forward menghitung setiap elemen dengan loop fitur; backward memakai perkalian
per blok dan reduksi MLX. Checkpoint tetap NPZ.
"""

import math
from pathlib import Path

import numpy as np
import mlx.core as mx



_FORWARD_KERNEL = mx.fast.metal_kernel(
    name='explicit_feature_weight_sum',
    input_names=['x', 'weights'],
    output_names=['output'],
    source='''
        // 256 threads menghitung blok 64×64; tiap thread menyimpan 4×4 output.
        uint tx = thread_position_in_threadgroup.x;
        uint ty = thread_position_in_threadgroup.y;
        uint base_j = threadgroup_position_in_grid.x * 64;
        uint base_b = threadgroup_position_in_grid.y * 64;
        uint B = x_shape[0], I = x_shape[1], J = weights_shape[1];
        threadgroup float tile_x[64][16];
        threadgroup float tile_w[16][64];
        float sums[4][4] = {};
        for (uint start = 0; start < I; start += 16) {
            for (uint r = 0; r < 4; ++r) {
                uint b = base_b + ty + r * 16;
                uint j = base_j + tx + r * 16;
                tile_x[ty + r * 16][tx] = (b < B && start + tx < I)
                    ? x[b * I + start + tx] : 0.0f;
                tile_w[ty][tx + r * 16] = (start + ty < I && j < J)
                    ? weights[(start + ty) * J + j] : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = 0; i < 16; ++i) {
                for (uint r = 0; r < 4; ++r) {
                    float a = tile_x[ty + r * 16][i];
                    for (uint c = 0; c < 4; ++c) {
                        sums[r][c] += a * tile_w[i][tx + c * 16];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint r = 0; r < 4; ++r) {
            for (uint c = 0; c < 4; ++c) {
                uint b = base_b + ty + r * 16;
                uint j = base_j + tx + c * 16;
                if (b < B && j < J) output[b * J + j] = sums[r][c];
            }
        }
    ''',
)


class NeuralNetwork:
    def __init__(self, input_dim, num_classes, hidden_dims=(512, 256, 128)):
        sizes = (input_dim, *hidden_dims, num_classes)
        
        
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.hidden_dims = tuple(hidden_dims)
        self.n_layers = len(sizes) - 1
        rng = np.random.default_rng(42)
        self.params = {}

        for layer in range(1, self.n_layers + 1):
            self.params[f'w{layer}'] = rng.normal(
                0.0, math.sqrt(2.0 / sizes[layer - 1]),
                (sizes[layer - 1], sizes[layer]),
            ).astype(np.float32)

            self.params[f'b{layer}'] = np.zeros(sizes[layer], dtype=np.float32)
        self.cache = {}

    @staticmethod
    def _multiply(x, weights, as_gpu=False):

        if x.ndim != 2 or weights.ndim != 2 or x.shape[1] != weights.shape[0]:
            raise ValueError('Bentuk matriks tidak kompatibel')

        x, weights = mx.array(x), mx.array(weights)

        result = _FORWARD_KERNEL(
            inputs=[x, weights],
            template=[],
            grid=((weights.shape[1] + 63) // 64 * 16, (x.shape[0] + 63) // 64 * 16, 1),
            threadgroup=(16, 16, 1),
            output_shapes=[(x.shape[0], weights.shape[1])],
            output_dtypes=[mx.float32],
        )[0]

        return result if as_gpu else np.array(result)

    @staticmethod
    def _gradient_weights(previous, gradient):
        previous, gradient = mx.array(previous), mx.array(gradient)
        result = mx.zeros((previous.shape[1], gradient.shape[1]), dtype=mx.float32)
        for start in range(0, previous.shape[0], 32):
            products = previous[start:start + 32, :, None] * gradient[start:start + 32, None, :]
            result = result + mx.sum(products, axis=0)
        return np.array(result / previous.shape[0])

    @staticmethod
    def _gradient_inputs(gradient, weights):
        gradient, weights = mx.array(gradient), mx.array(weights)
        result = mx.zeros((gradient.shape[0], weights.shape[0]), dtype=mx.float32)
        for start in range(0, gradient.shape[1], 32):
            products = gradient[:, None, start:start + 32] * weights[None, :, start:start + 32]
            result = result + mx.sum(products, axis=2)
        return np.array(result)

    def forward(self, x, cache=True):

        x = np.asarray(x, dtype=np.float32)

        # if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] != self.input_dim or not np.isfinite(x).all():
        #     raise ValueError('Input harus batch 2D finite dengan dimensi fitur sesuai model')
        
        self.cache = {'input': x.copy()} if cache else {}

        if not cache:
            output = mx.array(x)

            for layer in range(1, self.n_layers):
                z = self._multiply(output, self.params[f'w{layer}'], as_gpu=True) + mx.array(self.params[f'b{layer}'])
                output = mx.maximum(z, 0)
                
            logits = self._multiply(output, self.params[f'w{self.n_layers}'], as_gpu=True) + mx.array(self.params[f'b{self.n_layers}'])
            exponents = mx.exp(logits - mx.max(logits, axis=1, keepdims=True))
            return np.array(exponents / mx.sum(exponents, axis=1, keepdims=True))
        output = x

        for layer in range(1, self.n_layers):
            z = self._multiply(output, self.params[f'w{layer}']) + self.params[f'b{layer}']
            self.cache[f'z{layer}'] = z
            output = np.maximum(z, 0)
            self.cache[f'a{layer}'] = output

        logits = self._multiply(output, self.params[f'w{self.n_layers}']) + self.params[f'b{self.n_layers}']
        exponents = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probabilities = exponents / np.sum(exponents, axis=1, keepdims=True)

        if cache:
            self.cache['v'] = logits
            self.cache['y_out'] = probabilities
        return probabilities

    def backward(self, x, y, learning_rate, pixel_weight=None, weight_decoy=1e-4):
        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)

        count = len(x)
        gradient = self.cache['y_out'] - y

        if pixel_weight is not None:
            pixel_weight = np.asarray(pixel_weight, dtype=np.float32)
           
            gradient *= pixel_weight[:, None]

        dw, db = {}, {}
        for layer in range(self.n_layers, 0, -1):

            previous = x if layer == 1 else self.cache[f'a{layer - 1}']
            weights = self.params[f'w{layer}']
            dw[layer] = self._gradient_weights(previous, gradient)
            db[layer] = np.sum(gradient, axis=0) / count

            if layer > 1:
                gradient = self._gradient_inputs(gradient, weights)
                gradient *= (self.cache[f'z{layer - 1}'] > 0)

        for layer in range(1, self.n_layers + 1):
            weights = self.params[f'w{layer}']
            self.params[f'w{layer}'] = weights - learning_rate * (dw[layer] + weight_decoy * weights)
            self.params[f'b{layer}'] -= learning_rate * db[layer]

        self.cache = {}

    def save_weights(self, filepath):
        path = Path(filepath).with_suffix('.npz')
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **self.params)

    def load_weights(self, filepath):
        path = Path(filepath).with_suffix('.npz')
        if not path.exists():
            return False
        try:
            with np.load(path, allow_pickle=False) as weights:
                if set(weights.files) != set(self.params) or any(
                    weights[key].shape != value.shape or not np.isfinite(weights[key]).all()
                    for key, value in self.params.items()
                ):
                    return False
                self.params = {key: np.array(weights[key], dtype=np.float32, copy=True) for key in self.params}
            self.cache = {}
            return True
        except (OSError, ValueError, KeyError):
            return False
