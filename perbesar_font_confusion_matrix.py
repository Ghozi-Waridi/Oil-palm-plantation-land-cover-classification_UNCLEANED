"""Perbesar angka PNG tanpa OCR; simpan salinan, jangan timpa gambar asli.

Jalankan: python3 perbesar_font_confusion_matrix.py
"""
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFont
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "CONFUSION MATRIX"
OUTPUT = ROOT / "CONFUSION MATRIX FONT BESAR"
FONT = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 44)


def enlarge(original):
    # ponytail: layout khusus PNG 2670x2066; layout baru perlu deteksi batas sel.
    if original.size != (2670, 2066):
        raise ValueError(f"Ukuran gambar tidak didukung: {original.size}")
    image = original.convert("RGB")
    before = image.copy()
    changed = []
    for row in range(3):
        for col in range(3):
            cx, cy = 160 + (col + 0.5) * 827, 93 + (row + 0.5) * 604
            box = (round(cx - 310), round(cy - 95), round(cx + 310), round(cy + 95))
            patch = before.crop(box)
            background = patch.getpixel((0, 0))
            difference = ImageChops.difference(patch, Image.new("RGB", patch.size, background))
            channels = difference.split()
            mask = ImageChops.lighter(ImageChops.lighter(channels[0], channels[1]), channels[2])
            bounds = mask.point(lambda value: 255 if value > 25 else 0).getbbox()
            if bounds is None:
                raise ValueError(f"Angka tidak ditemukan pada sel {row}, {col}")
            x0, y0, x1, y1 = bounds
            glyph = patch.crop((x0 - 2, y0 - 2, x1 + 2, y1 + 2))
            large = glyph.resize((glyph.width * 2, glyph.height * 2), Image.Resampling.LANCZOS)
            if large.width >= 800 or large.height >= 560:
                raise ValueError("Angka terlalu besar untuk sel")
            center_x = box[0] + (x0 + x1) / 2
            center_y = box[1] + (y0 + y1) / 2
            image.paste(background, box)
            position = (round(center_x - large.width / 2), round(center_y - large.height / 2))
            image.paste(large, position)
            changed.extend([box, (*position, position[0] + large.width, position[1] + large.height)])

    # Hanya label Background; label Green/Red dan judul tetap asli.
    horizontal = (430, 1925, 715, 1985)
    vertical = (85, 240, 140, 550)
    image.paste("white", horizontal)
    image.paste("white", vertical)
    ImageDraw.Draw(image).text((573, 1954), "Black", font=FONT, fill="black", anchor="mm")
    label = Image.new("RGB", (310, 55), "white")
    ImageDraw.Draw(label).text((155, 27), "Black", font=FONT, fill="black", anchor="mm")
    image.paste(label.rotate(90, expand=True), (85, 240))
    changed.extend([horizontal, vertical])

    # Runnable check: setiap piksel di luar angka/label harus tetap sama.
    difference = ImageChops.difference(before, image)
    for box in changed:
        difference.paste((0, 0, 0), box)
    assert difference.getbbox() is None, "Bagian selain angka/label ikut berubah"
    return image


if __name__ == "__main__":
    sources = sorted(SOURCE.glob("*.png"))
    if not sources:
        raise SystemExit("Tidak ada PNG sumber")
    OUTPUT.mkdir(exist_ok=True)
    if any((OUTPUT / path.name).exists() for path in sources):
        raise SystemExit("Output sudah ada; tidak ditimpa. Pindahkan output sebelum menjalankan ulang.")
    for path in sources:
        with Image.open(path) as original:
            result = enlarge(original)
            result.save(OUTPUT / path.name, dpi=(300, 300))
    assert len(list(OUTPUT.glob("*.png"))) == len(sources)
    print(f"Selesai: {len(sources)} gambar di {OUTPUT}")
