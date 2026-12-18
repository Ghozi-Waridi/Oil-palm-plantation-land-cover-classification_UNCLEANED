"""Tes regresi aplikasi segmentasi."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from config import CLASS_COLORS, PROJECT_DIR
from errors.model_load_error import ModelLoadError
from models.classifier import Classifier, extract_pixel_contexts
from processing.pipeline import colorize, segment_image
from processing.tiling import join_tiles, split_tiles


class TilingTests(unittest.TestCase):
    def test_exact_128_uses_original_image(self):
        image = np.zeros((128, 128, 3), dtype=np.uint8)
        grid = split_tiles(image)
        self.assertIs(grid.tiles[0], image)
        self.assertEqual(len(grid.tiles), 1)

    def test_partial_edges_and_small_images(self):
        for height, width in ((130, 257), (30, 70), (128, 130), (256, 256)):
            with self.subTest(size=(height, width)):
                image = np.zeros((height, width, 3), dtype=np.uint8)
                grid = split_tiles(image)
                pieces = [np.full((128, 128), i, dtype=np.uint8) for i in range(len(grid.tiles))]
                result = join_tiles(pieces, grid)
                self.assertEqual(result.shape, (height, width))
                for i, (y, x) in enumerate(grid.positions):
                    self.assertEqual(result[y, x], i)

    def test_invalid_input_and_rgb_palette(self):
        with self.assertRaises(ValueError):
            split_tiles(np.zeros((128, 128), dtype=np.uint8))
        self.assertEqual(tuple(colorize(np.array([[2]], dtype=np.uint8))[0, 0]), CLASS_COLORS[2])

