"""Prediksi dan visualisasi hasil segmentasi untuk skenario ROI."""

from pathlib import Path

import matplotlib.pyplot as plt
import mlx.core as mx
import numpy as np
from PIL import Image

from dataset_segmentasi import color_to_label, extract_patches


CLASS_NAMES = ("Background", "Green", "Red")
CLASS_COLORS = np.array(
    [
        [0, 0, 0],
        [0, 255, 0],
        [255, 0, 0],
    ],
    dtype=np.uint8,
)


def labels_to_rgb(labels: np.ndarray) -> np.ndarray:
    """Ubah label kelas 0, 1, 2 menjadi citra RGB."""
    labels = np.asarray(labels, dtype=np.intp)
    if labels.ndim != 2:
        raise ValueError("Label prediksi harus berupa array dua dimensi")
    if labels.size and (labels.min() < 0 or labels.max() >= len(CLASS_COLORS)):
        raise ValueError("Label prediksi di luar rentang kelas yang tersedia")
    return CLASS_COLORS[labels]


def _predict_features(model, features) -> np.ndarray:
    """Prediksi label untuk fitur patch berbentuk tinggi x lebar x fitur."""
    features = mx.array(features, dtype=mx.float32)
    if len(features.shape) != 3:
        raise ValueError("Fitur patch harus berbentuk (tinggi, lebar, jumlah_fitur)")

    height, width, feature_count = features.shape
    flat_features = mx.reshape(features, (-1, feature_count))
    probabilities = model.forward(flat_features)
    predicted = mx.argmax(probabilities, axis=1)
    mx.eval(predicted)
    return np.asarray(predicted).reshape(height, width)


def _save_figure(image, ground_truth, prediction, title, output_path: Path) -> None:
    """Simpan perbandingan citra, ground truth, dan prediksi."""
    figure, axes = plt.subplots(1, 3 if ground_truth is not None else 2, figsize=(15, 5))
    axes = np.atleast_1d(axes)

    axes[0].imshow(image)
    axes[0].set_title("Citra input")
    axes[0].axis("off")

    if ground_truth is not None:
        axes[1].imshow(labels_to_rgb(ground_truth))
        axes[1].set_title("Ground truth")
        axes[1].axis("off")
        prediction_axis = axes[2]
    else:
        prediction_axis = axes[1]

    prediction_axis.imshow(labels_to_rgb(prediction))
    prediction_axis.set_title("Prediksi")
    prediction_axis.axis("off")

    figure.suptitle(title)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def predict_test_image(model, test_dataset, image_index, fold, save_dir):
    """Prediksi satu sampel test dan simpan visualisasi PNG.

    ``test_dataset`` harus berupa ``SubsetDataset`` dari ``ColorSegmentationDataset``.
    """
    if not 0 <= image_index < len(test_dataset):
        raise IndexError(
            f"image_index={image_index} di luar rentang test dataset 0..{len(test_dataset) - 1}"
        )

    base_dataset = test_dataset.dataset
    source_index = int(test_dataset.indices[image_index])
    input_name, gt_name = base_dataset.valid_pairs[source_index]
    input_path = base_dataset.input_dir / input_name
    gt_path = base_dataset.gt_dir / gt_name

    image = np.asarray(Image.open(input_path).convert("RGB"))
    ground_truth_rgb = np.asarray(Image.open(gt_path).convert("RGB"))
    features, _ = test_dataset[image_index]
    prediction = _predict_features(model, features)
    ground_truth = color_to_label(ground_truth_rgb)

    output_path = Path(save_dir) / f"prediksi_test_fold{fold}_index{image_index}.png"
    _save_figure(
        image,
        ground_truth,
        prediction,
        f"Prediksi Test | Fold {fold} | Index {image_index}",
        output_path,
    )
    return {
        "fold": fold,
        "image_index": image_index,
        "input_path": input_path,
        "output_path": output_path,
        "prediction": prediction,
        "ground_truth": ground_truth,
    }


def predict_external_image(model, image_path, patch_size, fold, save_dir):
    """Prediksi satu gambar eksternal tanpa ground truth dan simpan PNG."""
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Gambar tidak ditemukan: {image_path}")

    image = np.asarray(Image.open(image_path).convert("RGB"))
    features = extract_patches(image.astype(np.float32) / 255.0, patch_size)
    prediction = _predict_features(model, features)

    output_path = Path(save_dir) / f"prediksi_eksternal_fold{fold}_{image_path.stem}.png"
    _save_figure(
        image,
        None,
        prediction,
        f"Prediksi Eksternal | Fold {fold} | {image_path.name}",
        output_path,
    )
    return {
        "fold": fold,
        "input_path": image_path,
        "output_path": output_path,
        "prediction": prediction,
    }
