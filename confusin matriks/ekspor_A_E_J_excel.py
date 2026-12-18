"""Confusion matrix per gambar A-E-J, ROI/non-ROI, fold 1–5 ke Excel."""

import argparse
from datetime import datetime
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from openpyxl import Workbook

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "APP"))

DATASETS = {
    "ROI": ("IMAGE ROI/FeatureROI_2", "IMAGE ROI/patcher/labels",
            "IMAGE ROI/OUTPUT/OUTPUT-A-E-J", "IMAGE ROI/SKENARIO/NeuralNetwork.py"),
    "non-ROI": ("IMAGE NO ROI/DATASET/feature_4_SimAm copy", "IMAGE NO ROI/DATASET/labels",
                "IMAGE NO ROI/RESULT-2/output-A-E-J", "IMAGE NO ROI/SKNEARIO/NeuralNetwork.py"),
}
CLASSES = ("Background", "Green", "Red")
CM_HEADERS = [f"aktual_{a}_prediksi_{p}" for a in CLASSES for p in CLASSES]


def confusion(actual, predicted):
    if actual.ndim != 2 or actual.size == 0 or actual.shape != predicted.shape:
        raise ValueError("Mask dan prediksi harus 2D, sama ukuran, tidak kosong.")
    for labels in (actual, predicted):
        if not np.issubdtype(labels.dtype, np.integer) or not np.isin(labels, (0, 1, 2)).all():
            raise ValueError("Label harus integer 0, 1, atau 2.")
    return np.bincount((actual.astype(np.int64) * 3 + predicted).ravel(), minlength=9).reshape(3, 3)


def class_rows(cm):
    total = int(cm.sum())
    for k, name in enumerate(CLASSES):
        tp = int(cm[k, k])
        fn = int(cm[k].sum()) - tp
        fp = int(cm[:, k].sum()) - tp
        tn = total - tp - fn - fp
        ratios = [(tp, tp + fp), (tp, tp + fn), (2 * tp, 2 * tp + fp + fn),
                  (tp, tp + fp + fn)]
        yield [name, tp, fp, fn, tn, *[n / d if d else None for n, d in ratios]]


def read_pair(image_path, mask_path):
    with Image.open(image_path) as image:
        rgb = np.array(image.convert("RGB"))
    with Image.open(mask_path) as image:
        mask = np.array(image.convert("RGB"))
    if rgb.shape != mask.shape:
        raise ValueError(f"Ukuran gambar dan mask berbeda: {image_path}")
    green = (mask[:, :, 0] < 50) & (mask[:, :, 1] > 200) & (mask[:, :, 2] < 50)
    red = (mask[:, :, 0] > 200) & (mask[:, :, 1] < 50) & (mask[:, :, 2] < 50)
    black = (mask < 50).all(axis=2)
    if not (green | red | black).all():
        raise ValueError(f"Warna mask di luar hitam/hijau/merah: {mask_path}")
    actual = np.zeros(mask.shape[:2], dtype=np.uint8)
    actual[green], actual[red] = 1, 2
    return rgb, actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="Batasi jumlah gambar per dataset untuk uji coba.")
    parser.add_argument("--output", type=Path, help="Path Excel baru; tidak menimpa file lama.")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit harus positif.")
    output = args.output or ROOT / "confusin matriks/hasil" / f"A-E-J_{datetime.now():%Y%m%d_%H%M%S_%f}.xlsx"
    if output.suffix.lower() != ".xlsx" or output.exists():
        parser.error("Output harus .xlsx baru, bukan file yang sudah ada.")

    # Periksa seluruh pasangan dan checkpoint sebelum inferensi.
    jobs = []
    for name, (inputs, masks, models, source) in DATASETS.items():
        inputs, masks, models, source = [ROOT / p for p in (inputs, masks, models, source)]
        images = sorted(inputs.glob("*.png"))
        if not images or {p.name for p in images} != {p.name for p in masks.glob("*.png")}:
            raise ValueError(f"Gambar/mask kosong atau nama pasangan tidak cocok: {name}")
        for path in [source, *[models / f"best_model_custom_fold{fold}.npz" for fold in range(1, 6)]]:
            if not path.is_file():
                raise FileNotFoundError(path)
        jobs.append((name, images[:args.limit], masks, models, source))

    from models.classifier import Classifier

    workbook = Workbook(write_only=True)
    notes = workbook.create_sheet("Keterangan")
    for row in [
        ["Skenario", "A-E-J"],
        ["Cakupan", "Semua gambar; bukan test-only. Dapat mencakup data training."],
        ["Input", "Feature map tersimpan sesuai konfigurasi training; tidak diekstrak ulang."],
        ["Confusion matrix", "Baris aktual, kolom prediksi. Satuan piksel."],
        ["TP/FP/FN/TN", "Per kelas, one-vs-rest. Jangan jumlahkan TN antar kelas."],
        ["Metrik", "Rasio 0–1; sel kosong berarti penyebut nol."],
        ["Batas gambar per dataset", args.limit if args.limit else "Tidak dibatasi"],
    ]:
        notes.append(row)
    summary = workbook.create_sheet("Ringkasan")
    summary.append(["Dataset", "Fold", "Jumlah_gambar", "Jumlah_piksel", *CM_HEADERS,
                    "Pixel_accuracy", "Kelas", "TP", "FP", "FN", "TN", "Precision", "Recall", "F1", "IoU"])
    for name, images, masks, models, source in jobs:
        sheet = workbook.create_sheet(name)
        sheet.append(["Gambar", "Fold", "Model", "Input", "Mask", "Jumlah_piksel", *CM_HEADERS,
                      "Pixel_accuracy", "Kelas", "TP", "FP", "FN", "TN", "Precision", "Recall", "F1", "IoU"])
        classifiers = [Classifier(model_path=models / f"best_model_custom_fold{f}.npz",
                                  model_source_path=source) for f in range(1, 6)]
        totals = [np.zeros((3, 3), dtype=np.int64) for _ in classifiers]
        for index, image_path in enumerate(images, 1):
            mask_path = masks / image_path.name
            rgb, actual = read_pair(image_path, mask_path)
            for fold, classifier in enumerate(classifiers, 1):
                predicted, _ = classifier.predict(rgb)
                cm = confusion(actual, predicted)
                totals[fold - 1] += cm
                base = [image_path.name, fold, str(classifier.model_path), str(image_path),
                        str(mask_path), int(cm.sum()), *cm.ravel().tolist(), float(np.trace(cm) / cm.sum())]
                for row in class_rows(cm):
                    sheet.append(base + row)
            print(f"{name}: {index}/{len(images)} gambar, 5 fold", flush=True)
        for fold, cm in enumerate(totals, 1):
            for row in class_rows(cm):
                summary.append([name, fold, len(images), int(cm.sum()), *cm.ravel().tolist(),
                                float(np.trace(cm) / cm.sum()), *row])
    output.parent.mkdir(parents=True, exist_ok=True)
    # Mode eksklusif mencegah hasil lama tertimpa.
    with output.open("xb") as stream:
        workbook.save(stream)
    print(f"Excel tersimpan: {output}", flush=True)


def self_test():
    actual = np.array([[0, 0, 1], [1, 2, 2]])
    predicted = np.array([[0, 1, 1], [2, 0, 2]])
    cm = confusion(actual, predicted)
    assert np.array_equal(cm, [[1, 1, 0], [0, 1, 1], [1, 0, 1]])
    for row in class_rows(cm):
        assert row[1:5] == [1, 1, 1, 3]
        assert row[5:8] == [0.5, 0.5, 0.5]
    assert list(class_rows(np.diag([3, 0, 0])))[1][5:] == [None] * 4
    try:
        confusion(actual, np.full(actual.shape, 3))
    except ValueError:
        pass
    else:
        raise AssertionError("Label tidak valid harus ditolak")
    print("Self-test lulus.")


if __name__ == "__main__":
    main()
