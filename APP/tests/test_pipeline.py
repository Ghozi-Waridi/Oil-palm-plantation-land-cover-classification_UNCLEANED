"""Tes regresi aplikasi segmentasi."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from config import CLASS_COLORS, PROJECT_DIR
from errors.model_load_error import ModelLoadError
from models.classifier import Classifier, extract_pixel_contexts
from processing.features import FeatureExtractor
from processing.pipeline import colorize, segment_image
from processing.tiling import join_tiles, split_tiles


class PipelineTests(unittest.TestCase):
    def test_batch_extract_features_array_matches_folder(self):
        from core.Feature_Extractor import batch_extract_features

        rgb = np.random.default_rng(42).integers(0, 256, (32, 32, 3), dtype=np.uint8)
        expected = batch_extract_features(rgb, seed=42)
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "input"
            output = Path(folder) / "output"
            source.mkdir()
            Image.fromarray(rgb).save(source / "image.png")
            batch_extract_features(source, output, seed=42)
            with Image.open(output / "image.png") as image:
                np.testing.assert_array_equal(np.asarray(image), expected)

    def test_extraction_without_simam(self):
        from unittest.mock import patch
        from core.Feature_Extractor import batch_extract_features

        rgb = np.zeros((32, 32, 3), dtype=np.uint8)
        with patch("core.Feature_Extractor.simam", side_effect=AssertionError("SimAM dipanggil")):
            result = batch_extract_features(rgb, seed=42, use_simam=False)
        self.assertEqual(result.shape, rgb.shape)
        self.assertEqual(result.dtype, np.uint8)

    def test_feature_extractor_accepts_rgb_hwc(self):
        features = FeatureExtractor(seed=42).extract(np.zeros((32, 32, 3), dtype=np.uint8))
        self.assertEqual(features.shape, (32, 32, 3))
        self.assertEqual(features.dtype, np.uint8)

    def test_end_to_end_128(self):
        image = Image.fromarray(np.zeros((128, 128, 3), dtype=np.uint8))
        result = segment_image(image)
        self.assertEqual(result.labels.shape, (128, 128))
        self.assertEqual(result.tile_count, 1)
        self.assertFalse(result.tiled)

