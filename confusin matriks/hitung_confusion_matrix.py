"""Hitungan per piksel dan rincian manual, dipakai bersama oleh notebook ROI/non-ROI."""

import csv
from datetime import datetime
from pathlib import Path
import sys

import numpy as np

# Konfigurasi untuk menjalankan file ini langsung; notebook memiliki konfigurasinya sendiri.
IMAGE_PATH = r""
MASK_PATH = r""
MODEL_PATH = r""
INPUT_IS_FEATURE_MAP = True
CLASS_NAMES = ("Background", "Green", "Red")
PALETTE = np.array(((0, 0, 0), (0, 255, 0), (255, 0, 0)), dtype=np.uint8)
PROJECT_DIR = Path(__file__).resolve().parent.parent


def count_confusion(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    if actual.ndim != 2 or actual.size == 0 or actual.shape != predicted.shape:
        raise ValueError("Aktual dan prediksi harus matriks 2D, sama ukuran, tidak kosong.")
    for labels in (actual, predicted):
        if not np.issubdtype(labels.dtype, np.integer) or not np.isin(labels, (0, 1, 2)).all():
            raise ValueError("Label harus integer 0, 1, atau 2.")
    cm = np.zeros((3, 3), dtype=np.int64)
    for a, p in zip(actual.flat, predicted.flat):
        cm[int(a), int(p)] += 1
    return cm


def fraction(name, numerator, denominator):
    result = f"{numerator / denominator:.6f} ({100 * numerator / denominator:.2f}%)" if denominator else "tidak terdefinisi (penyebut nol)"
    return f"{name} = {numerator} / {denominator} = {result}"


def manual_report(cm):
    total = int(cm.sum())
    lines = ["CONFUSION MATRIX SATU GAMBAR", "Baris = aktual; kolom = prediksi.",
             "Urutan kelas: Background, Green, Red", str(cm), f"Jumlah piksel = {total}"]
    for k, name in enumerate(("Background", "Green", "Red")):
        tp = int(cm[k, k])
        fn = int(cm[k].sum()) - tp
        fp = int(cm[:, k].sum()) - tp
        tn = total - tp - fn - fp
        lines.extend(["", f"Kelas {name} (one-vs-rest):",
                      f"TP = CM[{k},{k}] = {tp}",
                      f"FN = jumlah baris - TP = {int(cm[k].sum())} - {tp} = {fn}",
                      f"FP = jumlah kolom - TP = {int(cm[:, k].sum())} - {tp} = {fp}",
                      f"TN = total - TP - FN - FP = {total} - {tp} - {fn} - {fp} = {tn}",
                      fraction("Precision = TP / (TP + FP)", tp, tp + fp),
                      fraction("Recall = TP / (TP + FN)", tp, tp + fn),
                      fraction("F1 = 2TP / (2TP + FP + FN)", 2 * tp, 2 * tp + fp + fn),
                      fraction("IoU = TP / (TP + FP + FN)", tp, tp + fp + fn)])
    lines.extend(["", fraction("Pixel accuracy = jumlah diagonal / total piksel", int(np.trace(cm)), total),
                  "Metrik satu gambar bukan ukuran performa seluruh dataset."])
    return "\n".join(lines)


def main():
    from PIL import Image

    paths = []
    for name, value in (("IMAGE_PATH", IMAGE_PATH), ("MASK_PATH", MASK_PATH), ("MODEL_PATH", MODEL_PATH)):
        if not value.strip():
            raise ValueError(f"Isi {name} dengan full path file terlebih dahulu.")
        path = Path(value).expanduser()
        if not path.is_absolute() or not path.is_file():
            raise ValueError(f"{name} harus full path file yang tersedia: {path}")
        paths.append(path)
    image_path, mask_path, model_path = paths
    with Image.open(image_path) as image:
        rgb = np.array(image.convert("RGB"))
    with Image.open(mask_path) as image:
        mask = np.array(image.convert("RGB"))
    if rgb.shape != mask.shape:
        raise ValueError(f"Ukuran gambar {rgb.shape} berbeda dari mask {mask.shape}.")
    actual = np.zeros(mask.shape[:2], dtype=np.uint8)
    green = (mask[:, :, 0] < 50) & (mask[:, :, 1] > 200) & (mask[:, :, 2] < 50)
    red = (mask[:, :, 0] > 200) & (mask[:, :, 1] < 50) & (mask[:, :, 2] < 50)
    black = (mask < 50).all(axis=2)
    if not (green | red | black).all():
        raise ValueError("Mask memuat warna di luar hitam/hijau/merah. Periksa anotasi; gunakan mask PNG.")
    actual[green], actual[red] = 1, 2
    sys.path.insert(0, str(PROJECT_DIR / "APP"))
    from models.classifier import Classifier
    if INPUT_IS_FEATURE_MAP:
        predicted, _ = Classifier(model_path=model_path).predict(rgb)
    else:
        from config import TILE_SIZE
        from processing.features import FeatureExtractor
        from processing.tiling import join_tiles, split_tiles
        grid = split_tiles(rgb, TILE_SIZE)
        classifier, extractor = Classifier(model_path=model_path), FeatureExtractor(seed=42)
        predicted = join_tiles([classifier.predict(extractor.extract(tile))[0] for tile in grid.tiles], grid)
    cm = count_confusion(actual, predicted)
    report = manual_report(cm)
    metadata = (f"Gambar: {image_path}\nMask: {mask_path}\nModel: {model_path}\n"
                f"Input berupa fitur: {INPUT_IS_FEATURE_MAP}\nUkuran: {rgb.shape[1]} x {rgb.shape[0]}\n\n")
    output = Path(__file__).resolve().parent / "hasil" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    with (output / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("Aktual / Prediksi", *CLASS_NAMES))
        for name, row in zip(CLASS_NAMES, cm):
            writer.writerow((name, *row))
    with (output / "rincian_per_piksel.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("y", "x", "aktual", "prediksi", "benar"))
        for y, x in np.ndindex(actual.shape):
            a, p = int(actual[y, x]), int(predicted[y, x])
            writer.writerow((y, x, CLASS_NAMES[a], CLASS_NAMES[p], int(a == p)))
    (output / "perhitungan_manual.txt").write_text(metadata + report + "\n", encoding="utf-8")
    Image.fromarray(PALETTE[predicted]).save(output / "prediksi.png")
    print(metadata + report + f"\nHasil tersimpan: {output}")


def self_test():
    actual = np.array([[0, 0, 1], [1, 2, 2]])
    predicted = np.array([[0, 1, 1], [2, 0, 2]])
    cm = count_confusion(actual, predicted)
    assert np.array_equal(cm, [[1, 1, 0], [0, 1, 1], [1, 0, 1]])
    assert cm.sum() == actual.size
    assert "50.00%" in manual_report(cm)
    assert "tidak terdefinisi" in manual_report(np.diag([3, 0, 0]))
    print("Self-test lulus.")


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        self_test()
    elif sys.argv[1:]:
        raise SystemExit("Jalankan tanpa argumen atau gunakan --self-test.")
    else:
        try:
            main()
        except (ValueError, OSError, ImportError) as error:
            raise SystemExit(f"Gagal: {error}") from error
