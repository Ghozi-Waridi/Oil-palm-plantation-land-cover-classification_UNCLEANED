

"""Pipeline timing A-E-J: one uninterrupted wall-clock interval per run."""
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image


def read_rgb(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def tile_regions(height, width, tile_size):
    for y in range(0, height, tile_size):
        for x in range(0, width, tile_size):
            yield y, x, min(tile_size, height - y), min(tile_size, width - x)


def classify_features(features, model, window_size, batch_size):
    if features.ndim != 3 or features.shape[2] != 3 or not np.isfinite(features).all():
        raise ValueError("Feature map harus RGB HWC finite.")
    if window_size < 1 or window_size % 2 != 1 or batch_size < 1:
        raise ValueError("window_size harus ganjil positif; batch_size harus positif.")
    if model.input_dim != window_size ** 2 * 3:
        raise ValueError("Ukuran jendela tidak sesuai bobot NN.")
    image = np.clip(features, 0, 255).astype(np.uint8).astype(np.float32) / 255.0
    height, width = image.shape[:2]
    pad = window_size // 2
    padded = np.pad(image, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, (window_size, window_size), axis=(0, 1)
    ).transpose(0, 1, 3, 4, 2)
    labels = np.empty(height * width, dtype=np.uint8)
    for offset in range(0, height * width, batch_size):
        indices = np.arange(offset, min(offset + batch_size, height * width))
        batch = np.ascontiguousarray(windows[indices // width, indices % width]).reshape(len(indices), -1)
        probabilities = np.asarray(model.forward(batch, cache=False))
        if probabilities.shape != (len(indices), 3) or not np.isfinite(probabilities).all():
            raise ValueError("Keluaran NN tidak valid.")
        labels[indices] = probabilities.argmax(axis=1)
    return labels.reshape(height, width)


def run_pipeline(image_path, model, extractor, run_dir, *, patched,
                 tile_size=128, window_size=21, batch_size=1024, seed=42,
                 weights_path=None, model_factory=None):
    """Timer tunggal meliputi pembuatan model dan folder sampai prediksi ditulis."""
    if tile_size < 32:
        raise ValueError("Ukuran tile minimal 32 untuk feature extractor.")
    if weights_path is not None and not Path(weights_path).expanduser().is_file():
        raise FileNotFoundError(f"Bobot tidak ditemukan: {weights_path}")
    run_dir = Path(run_dir)
    if run_dir.exists():
        raise FileExistsError(f"Folder hasil sudah ada: {run_dir}")

    start = perf_counter()
    if model_factory is not None:
        model = model_factory()
    run_dir.mkdir(parents=True, exist_ok=False)
    if weights_path is not None and not model.load_weights(Path(weights_path).expanduser()):
        raise ValueError("Bobot rusak atau arsitektur berbeda dari A-E-J.")
    image = read_rgb(image_path)
    height, width = image.shape[:2]
    if min(height, width) < 32:
        raise ValueError("Gambar minimal 32×32 piksel.")
    prediction = np.empty((height, width), dtype=np.uint8)
    regions = list(tile_regions(height, width, tile_size)) if patched else [(0, 0, height, width)]
    if patched:
        patch_dir = run_dir / "patches"
        patch_dir.mkdir()
        for index, (y, x, h, w) in enumerate(regions):
            tile = np.pad(image[y:y+h, x:x+w], ((0, tile_size-h), (0, tile_size-w), (0, 0)), mode="edge")
            Image.fromarray(tile).save(patch_dir / f"{index:06d}.png")
    for index, (y, x, h, w) in enumerate(regions):
        tile = read_rgb(patch_dir / f"{index:06d}.png") if patched else image
        features = np.asarray(extractor(tile, seed=seed))
        if features.shape != tile.shape:
            raise ValueError(f"Ukuran fitur {features.shape} tidak sama dengan input {tile.shape}.")
        labels = classify_features(features, model, window_size, batch_size)
        prediction[y:y+h, x:x+w] = labels[:h, :w]
    Image.fromarray(prediction).save(run_dir / "labels.png")
    palette = np.array([[0, 0, 0], [0, 255, 0], [255, 0, 0]], dtype=np.uint8)
    Image.fromarray(palette[prediction]).save(run_dir / "prediksi_rgb.png")
    total = perf_counter() - start
    return prediction, {
        "total_dari_awal_sampai_akhir_detik": total,
        "piksel_per_detik": height * width / total,
        "jumlah_patch": len(regions) if patched else 0,
        "piksel_nn": len(regions) * tile_size ** 2 if patched else height * width,
    }


def benchmark(image_path, weights_path, output_dir, model, extractor, *, repeats=3,
              tile_size=128, window_size=21, batch_size=1024, seed=42):
    import json
    import pandas as pd

    image_path, weights_path = Path(image_path).expanduser(), Path(weights_path).expanduser()
    if not image_path.is_file():
        raise FileNotFoundError(f"Ganti IMAGE_PATH dengan gambar yang tersedia: {image_path}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"Bobot tidak ditemukan: {weights_path}")
    if repeats < 1 or tile_size < 32 or batch_size < 1 or window_size < 1 or window_size % 2 != 1:
        raise ValueError("Periksa repeats, tile_size, batch_size, dan window_size.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    rows, predictions = [], {}
    for repeat in range(1, repeats + 1):
        for patched in ((False, True) if repeat % 2 else (True, False)):
            mode = "patch_disk" if patched else "gambar_utuh"
            labels, times = run_pipeline(
                image_path, model, extractor, output_dir / f"ulang_{repeat}_{mode}",
                patched=patched, tile_size=tile_size, window_size=window_size,
                batch_size=batch_size, seed=seed, weights_path=weights_path,
            )
            predictions[mode] = labels
            rows.append({"skenario": mode, "ulangan": repeat, **times})
            print(f"{mode}, ulangan {repeat}: {times['total_dari_awal_sampai_akhir_detik']:.3f} detik")
    detail = pd.DataFrame(rows)
    detail.to_csv(output_dir / "waktu_detail.csv", index=False)
    summary = detail.groupby("skenario")[["total_dari_awal_sampai_akhir_detik", "piksel_per_detik"]].agg(
        ["mean", "std", "min", "max"]
    )
    summary.to_csv(output_dir / "waktu_ringkasan.csv")
    metadata = {
        "image_path": str(image_path.resolve()), "weights_path": str(weights_path.resolve()),
        "extractor": f"{extractor.__module__}.{extractor.__name__}",
        "seed": seed, "tile_size": tile_size, "window_size": window_size,
        "batch_size": batch_size, "repeats": repeats,
        "kesamaan_prediksi_ulangan_terakhir": float(np.mean(predictions["gambar_utuh"] == predictions["patch_disk"])),
        "waktu": "Satu interval perf_counter tanpa henti: sebelum persiapan folder/model, berakhir setelah ekspor hasil prediksi. CSV/ringkasan di luar timer.",
        "catatan": "Bukan akurasi. Konteks batas tile dapat mengubah prediksi. I/O dapat memakai cache OS.",
    }
    (output_dir / "konfigurasi.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return detail, summary, metadata
