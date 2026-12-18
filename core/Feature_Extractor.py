

import random
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

if __package__:
    from .conv import static_conv
    from .pooling import create_random_indices, max_pool2d, max_unpool2d
    from .SimAm import simam
else:
    from conv import static_conv
    from pooling import create_random_indices, max_pool2d, max_unpool2d
    from SimAm import simam


def process_single_image(image, seed=None, use_simam=True):
    """Terima gambar RGB CHW skala 0–255; kembalikan feature map CHW."""
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 3 or image.shape[0] != 3 or min(image.shape[1:]) < 32:
        raise ValueError("Input harus RGB CHW dengan tinggi dan lebar minimal 32")
    rng = random.Random(seed)

    conv2 = static_conv(static_conv(image))
    pool1 = max_pool2d(conv2)
    conv4 = static_conv(static_conv(pool1))
    pool2 = max_pool2d(conv4)
    conv7 = static_conv(static_conv(static_conv(pool2)))
    pool3 = max_pool2d(conv7)
    conv10 = static_conv(static_conv(static_conv(pool3)))
    pool4 = max_pool2d(conv10)
    conv13 = static_conv(static_conv(static_conv(pool4)))
    pool5 = max_pool2d(conv13)

    bridge = simam(pool5) if use_simam else pool5

    un1 = max_unpool2d(bridge, create_random_indices(bridge, conv13.shape[1:], rng), conv13.shape[1:])
    conv16 = static_conv(static_conv(static_conv(un1)))
    un2 = max_unpool2d(pool4, create_random_indices(pool4, conv10.shape[1:], rng), conv10.shape[1:])
    conv19 = static_conv(static_conv(static_conv(un2)))
    un3 = max_unpool2d(pool3, create_random_indices(pool3, conv7.shape[1:], rng), conv7.shape[1:])
    conv22 = static_conv(static_conv(static_conv(un3)))
    un4 = max_unpool2d(pool2, create_random_indices(pool2, conv4.shape[1:], rng), conv4.shape[1:])
    conv24 = static_conv(static_conv(un4))
    un5 = max_unpool2d(pool1, create_random_indices(pool1, conv2.shape[1:], rng), conv2.shape[1:])
    return static_conv(static_conv(un5))


def batch_extract_features(input_folder, output_folder=None, seed=None, use_simam=True):
    if isinstance(input_folder, np.ndarray):
        image = np.asarray(input_folder)
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Input harus gambar RGB HWC dengan 3 kanal")
        feature_map = process_single_image(image.transpose(2, 0, 1), seed=seed, use_simam=use_simam)
        return np.clip(feature_map.transpose(1, 2, 0), 0, 255).astype(np.uint8)
    if output_folder is None:
        raise ValueError("output_folder wajib untuk pemrosesan folder")

    input_folder, output_folder = Path(input_folder), Path(output_folder)
  
    files = sorted(p for p in input_folder.iterdir()
                   if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    output_folder.mkdir(parents=True, exist_ok=True)
    variant = "FE_4 (SimAM bridge)" if use_simam else "FE tanpa SimAM"
    print(f"Ditemukan {len(files)} gambar RGB. {variant} dimulai...")
    for path in tqdm(files, desc=f"Ekstraksi Fitur {variant}"):
        try:
            with Image.open(path) as image:
                image_t = np.asarray(image.convert("RGB"), dtype=np.float32).transpose(2, 0, 1)
            feature_map = process_single_image(image_t, seed=seed, use_simam=use_simam).transpose(1, 2, 0)
            Image.fromarray(np.clip(feature_map, 0, 255).astype(np.uint8)).save(output_folder / path.name)
        except (OSError, ValueError) as error:
            print(f"\nGagal memproses {path.name}: {error}")


if __name__ == "__main__":
    INPUT_DIR = "/Users/ghoziwaridi/PEMOGRAMAN/Python/penelitian/Sawit_MLX/FIKS BANGET CODINGAN/IMAGE NO ROI/DATASET/images"
    OUTPUT_DIR = "/Users/ghoziwaridi/PEMOGRAMAN/Python/penelitian/Sawit_MLX/FIKS BANGET CODINGAN/IMAGE NO ROI/DATASET/feature_4_SimAm copy"
    batch_extract_features(INPUT_DIR, OUTPUT_DIR, use_simam=True)
