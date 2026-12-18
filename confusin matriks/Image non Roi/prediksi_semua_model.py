from pathlib import Path
import sys
from datetime import datetime

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "APP"))
from config import FEATURE_RANDOM_SEED, TILE_SIZE
from models.classifier import Classifier
from processing.features import FeatureExtractor
from processing.tiling import join_tiles, split_tiles

SCENARIOS = ("A-E-I", "A-E-J", "A-F-I", "A-F-J", "B-E-I", "B-E-J", "B-F-I", "B-F-J")
PALETTE = np.array(((0, 0, 0), (0, 200, 0), (200, 0, 0)), dtype=np.uint8)


def main():
    image_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "IMAGE ROI/patcher/images/00524.png"
    if len(sys.argv) > 2:
        raise SystemExit("Gunakan: python prediksi_semua_model.py [path_gambar]")
    with Image.open(image_path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    models = [(name, fold, ROOT / f"IMAGE NO ROI/RESULT-2/output-{name}/best_model_custom_fold{fold}.npz")
              for name in SCENARIOS for fold in range(1, 6)]
    missing = [str(path) for _, _, path in models if not path.is_file()]
    if missing:
        raise FileNotFoundError("Model tidak ditemukan:\n" + "\n".join(missing))
    grid = split_tiles(rgb, TILE_SIZE)
    extractor = FeatureExtractor(seed=FEATURE_RANDOM_SEED)
    features = [extractor.extract(tile) for tile in grid.tiles]
    output = ROOT / "confusin matriks/Image non Roi/hasil" / f"prediksi_{image_path.stem}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    output.mkdir(parents=True, exist_ok=False)
    for name, fold, path in models:
        classifier = Classifier(model_path=path)
        labels = join_tiles([classifier.predict(tile)[0] for tile in features], grid)
        if labels.shape != rgb.shape[:2] or not np.isin(labels, (0, 1, 2)).all():
            raise ValueError(f"Prediksi tidak valid: {path}")
        destination = output / f"prediksi_{image_path.stem}_{name}_fold{fold}.png"
        Image.fromarray(PALETTE[labels]).save(destination)
        print(destination, flush=True)
    print(f"Selesai: {len(models)} prediksi di {output}")


if __name__ == "__main__":
    main()
