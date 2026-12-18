"""Orkestrasi inferensi, terpisah dari UI Streamlit."""

from dataclasses import dataclass
from typing import Callable

import numpy as np
from PIL import Image

from config import CLASS_COLORS, FEATURE_RANDOM_SEED, TILE_SIZE
from processing.features import FeatureExtractor
from models.classifier import Classifier
from processing.tiling import join_tiles, split_tiles


@dataclass(frozen=True)
class SegmentationResult:
    labels: np.ndarray
    preview: np.ndarray
    tile_count: int
    tiled: bool


def colorize(labels: np.ndarray) -> np.ndarray:
    palette = np.array(list(CLASS_COLORS.values()), dtype=np.uint8)
    return palette[labels]


def segment_image(image: Image.Image, progress: Callable[[float], None] | None = None) -> SegmentationResult:
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    grid = split_tiles(rgb, TILE_SIZE)
    classifier = Classifier()  # Fail closed sebelum ekstraksi fitur dimulai.
    extractor = FeatureExtractor(seed=FEATURE_RANDOM_SEED)
    maps = []
    for index, tile in enumerate(grid.tiles):
        feature_map = extractor.extract(tile)
        labels, _ = classifier.predict(feature_map)
        maps.append(labels)
        if progress is not None:
            progress((index + 1) / len(grid.tiles))
    labels = join_tiles(maps, grid)
    return SegmentationResult(
        labels, colorize(labels), len(grid.tiles), rgb.shape[:2] != (TILE_SIZE, TILE_SIZE)
    )
