

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}

# Lebar tampilan jendela saat anotasi (gambar drone biasanya sangat besar,
# jadi ditampilkan diperkecil dulu; koordinat otomatis dikonversi balik ke
# resolusi asli).
DISPLAY_WIDTH = 1200


def list_images(input_dir: str):
    p = Path(input_dir)
    return sorted([f for f in p.iterdir() if f.suffix.lower() in IMG_EXTS])


def load_annotations(path: str) -> dict:
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return {}


def save_annotations(path: str, data: dict):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


# ---------------------------------------------------------------------------
# TAHAP 1: ANOTASI INTERAKTIF
# ---------------------------------------------------------------------------

def annotate(input_dir: str, annotations_path: str):
    images = list_images(input_dir)
    if not images:
        print(f"Tidak ada gambar ditemukan di: {input_dir}")
        return

    annotations = load_annotations(annotations_path)
    points = []  # titik poligon di koordinat gambar TAMPILAN (bukan resolusi asli)

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN:
            if points:
                points.pop()

    window = "ROI Annotator - klik: tambah titik | klik kanan: hapus | s: simpan | r: reset | n: lewati | q: keluar"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, on_mouse)

    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"Gagal membaca {img_path}, dilewati.")
            continue

        h, w = img.shape[:2]
        scale = DISPLAY_WIDTH / w
        disp_w, disp_h = DISPLAY_WIDTH, int(h * scale)
        base_disp = cv2.resize(img, (disp_w, disp_h))

        points = []
        name = img_path.name

        while True:
            frame = base_disp.copy()
            for pt in points:
                cv2.circle(frame, pt, 4, (0, 0, 255), -1)
            if len(points) > 1:
                cv2.polylines(frame, [np.array(points)], isClosed=True,
                               color=(0, 255, 0), thickness=2)
            cv2.putText(frame, name, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 255), 2)
            cv2.imshow(window, frame)
            key = cv2.waitKey(20) & 0xFF

            if key == ord("s"):
                if len(points) >= 3:
                    # konversi balik ke koordinat resolusi asli
                    orig_pts = [[px / scale, py / scale] for px, py in points]
                    annotations[name] = orig_pts
                    save_annotations(annotations_path, annotations)
                    print(f"Tersimpan ROI untuk {name} ({len(orig_pts)} titik).")
                else:
                    print("Butuh minimal 3 titik untuk membentuk poligon.")
                    continue
                break
            elif key == ord("r"):
                points = []
            elif key == ord("n"):
                print(f"Melewati {name}.")
                break
            elif key == ord("q"):
                cv2.destroyAllWindows()
                print("Keluar. Anotasi yang sudah disimpan tetap ada di",
                      annotations_path)
                return

    cv2.destroyAllWindows()
    print("Selesai anotasi semua gambar. Disimpan di", annotations_path)


# ---------------------------------------------------------------------------
# TAHAP 2: CROP BERDASARKAN ANOTASI
# ---------------------------------------------------------------------------

def crop_with_padding(img: np.ndarray, polygon: np.ndarray, padding: int):
    h, w = img.shape[:2]
    x, y, bw, bh = cv2.boundingRect(polygon)
    x0 = max(0, x - padding)
    y0 = max(0, y - padding)
    x1 = min(w, x + bw + padding)
    y1 = min(h, y + bh + padding)
    return img[y0:y1, x0:x1], (x0, y0, x1, y1)


def make_masked(img: np.ndarray, polygon: np.ndarray, padding: int):
    """Area di luar poligon (yang sudah di-dilasi sebesar padding) dibuat hitam,
    sehingga hanya kanal + zona sekitarnya (buffer) yang tersisa."""
    mask = np.zeros(img.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [polygon], 255)
    if padding > 0:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (padding * 2 + 1, padding * 2 + 1))
        mask = cv2.dilate(mask, kernel)
    out = cv2.bitwise_and(img, img, mask=mask)
    return out, mask


def crop_all(input_dir: str, annotations_path: str, output_dir: str,
             padding: int, masked: bool, qa_overlay: bool):
    annotations = load_annotations(annotations_path)
    if not annotations:
        print("Tidak ada anotasi ditemukan. Jalankan mode 'annotate' dulu, "
              "atau isi roi_annotations.json secara manual.")
        return

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if qa_overlay:
        qa_dir = out_dir / "qa_overlay"
        qa_dir.mkdir(exist_ok=True)
    if masked:
        masked_dir = out_dir / "masked"
        masked_dir.mkdir(exist_ok=True)
    crop_dir = out_dir / "cropped"
    crop_dir.mkdir(exist_ok=True)

    for name, pts in annotations.items():
        img_path = Path(input_dir) / name
        if not img_path.exists():
            print(f"Lewati {name}: file tidak ditemukan di {input_dir}")
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"Lewati {name}: gagal dibaca.")
            continue

        polygon = np.array(pts, dtype=np.int32)

        cropped, box = crop_with_padding(img, polygon, padding)
        out_path = crop_dir / name
        cv2.imwrite(str(out_path), cropped)
        print(f"[cropped] {name} -> {out_path.name}  bbox={box}  ukuran={cropped.shape[1]}x{cropped.shape[0]}")

        if masked:
            m_img, _ = make_masked(img, polygon, padding)
            m_crop, _ = crop_with_padding(m_img, polygon, padding)
            cv2.imwrite(str(masked_dir / name), m_crop)

        if qa_overlay:
            overlay = img.copy()
            cv2.polylines(overlay, [polygon], isClosed=True, color=(0, 255, 0), thickness=6)
            x0, y0, x1, y1 = box
            cv2.rectangle(overlay, (x0, y0), (x1, y1), (0, 0, 255), 6)
            disp = cv2.resize(overlay, (1000, int(1000 * overlay.shape[0] / overlay.shape[1])))
            cv2.imwrite(str(qa_dir / name), disp)

    print("\nSelesai. Hasil ada di:", out_dir.resolve())


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="ROI toolkit untuk kanal perairan pada citra drone/udara")
    sub = ap.add_subparsers(dest="mode", required=True)

    ap_annotate = sub.add_parser("annotate", help="Tandai poligon kanal + sekitarnya secara interaktif")
    ap_annotate.add_argument("--input", required=True, help="Folder berisi gambar dataset")
    ap_annotate.add_argument("--annotations", default="roi_annotations.json")

    ap_crop = sub.add_parser("crop", help="Crop ROI berdasarkan hasil anotasi")
    ap_crop.add_argument("--input", required=True, help="Folder berisi gambar dataset")
    ap_crop.add_argument("--annotations", default="roi_annotations.json")
    ap_crop.add_argument("--output", default="output_roi")
    ap_crop.add_argument("--padding", type=int, default=150,
                          help="Piksel tambahan di sekitar kanal yang ikut diambil (default 150)")
    ap_crop.add_argument("--masked", action="store_true",
                          help="Simpan juga versi masked (di luar buffer kanal dihitamkan)")
    ap_crop.add_argument("--no-qa", dest="qa_overlay", action="store_false",
                          help="Jangan simpan gambar overlay untuk QA")

    args = ap.parse_args()

    if args.mode == "annotate":
        annotate(args.input, args.annotations)
    elif args.mode == "crop":
        crop_all(args.input, args.annotations, args.output, args.padding,
                  args.masked, args.qa_overlay)


if __name__ == "__main__":
    main()
