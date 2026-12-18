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


class ModelTests(unittest.TestCase):
    def test_checkpoint_default_and_reference_contexts(self):
        classifier = Classifier(
            PROJECT_DIR / "IMAGE NO ROI/RESULT/output-A-E-I/best_model_custom_fold1.npz",
            PROJECT_DIR / "IMAGE NO ROI/code/NeuralNetwork.py",
        )
        self.assertEqual(classifier.model.hidden_dims, (512, 256, 128))
        from common.source_loader import load_source
        source = load_source(PROJECT_DIR / "IMAGE NO ROI/code/dataset_segmentasi.py")
        image = np.arange(12 * 13 * 3, dtype=np.uint8).reshape(12, 13, 3)
        expected = source.extract_patches(image.astype(np.float32) / 255.0, 21)
        np.testing.assert_array_equal(extract_pixel_contexts(image), expected.reshape(-1, 1323))

    def test_missing_and_malformed_checkpoint_fail_closed(self):
        with self.assertRaises(ModelLoadError):
            Classifier(Path("/missing/model.npz"))
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.npz"
            np.savez(bad, w1=np.zeros((3, 4)), b1=np.zeros(4))
            with self.assertRaises(ModelLoadError):
                Classifier(bad)

