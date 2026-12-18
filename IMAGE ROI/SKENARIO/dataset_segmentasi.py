"""Dataset dan pembentukan batch untuk segmentasi warna."""

from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image


CLASS_NAMES = ("Background", "Green", "Red")


def color_to_label(rgb: np.ndarray) -> np.ndarray:
    labels = np.zeros(rgb.shape[:2], dtype=np.int32)
    labels[(rgb[:, :, 0] < 50) & (rgb[:, :, 1] > 200) & (rgb[:, :, 2] < 50)] = 1
    labels[(rgb[:, :, 0] > 200) & (rgb[:, :, 1] < 50) & (rgb[:, :, 2] < 50)] = 2
    return labels


def extract_patches(image: np.ndarray, patch_size: int) -> np.ndarray:
    pad = patch_size // 2
    padded = np.pad(image, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    patches = np.lib.stride_tricks.sliding_window_view(
        padded, (patch_size, patch_size), axis=(0, 1)
    )
    patches = patches.transpose(0, 1, 3, 4, 2)
    height, width, _, _, channels = patches.shape
    return patches.reshape(height, width, patch_size * patch_size * channels)


class ColorSegmentationDataset:
    """Pasangan citra input dan mask dengan nama file yang sama."""

    def __init__(self, input_dir, gt_dir, patch_size=21):
        self.input_dir = Path(input_dir)
        self.gt_dir = Path(gt_dir)
        self.patch_size = patch_size

        gt_files = {path.name for path in self.gt_dir.iterdir() if path.is_file()}
        self.valid_pairs = [
            (path.name, path.name)
            for path in sorted(self.input_dir.iterdir())
            if not path.name.startswith(".") and path.name in gt_files
        ]

    def __len__(self):
        return len(self.valid_pairs)

    def __getitem__(self, index):
        input_name, gt_name = self.valid_pairs[index]
        image = np.array(
            Image.open(self.input_dir / input_name).convert("RGB"), dtype=np.float32
        ) / 255.0
        ground_truth = np.array(Image.open(self.gt_dir / gt_name).convert("RGB"))
        features = extract_patches(image, self.patch_size)
        labels = color_to_label(ground_truth)
        return mx.array(features, dtype=mx.float32), mx.array(labels, dtype=mx.int32)


class SubsetDataset:
    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = np.asarray(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.dataset[int(self.indices[index])]


def get_dataloader(dataset, batch_size, shuffle=True):
    """Kembalikan generator function agar dapat dipakai ulang setiap epoch."""
    def loader():
        indices = np.arange(len(dataset))
        if shuffle:
            np.random.shuffle(indices)
        for start in range(0, len(dataset), batch_size):
            batch = [dataset[int(index)] for index in indices[start:start + batch_size]]
            images, labels = zip(*batch)
            yield mx.stack(images), mx.stack(labels)
    return loader
