"""Adapter ekstraksi fitur Python murni."""

import random
import sys

import numpy as np

from config import FEATURE_RANDOM_SEED, PROJECT_DIR

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))
from core.Feature_Extractor import batch_extract_features


class FeatureExtractor:
    def __init__(self, seed: int = FEATURE_RANDOM_SEED):
        self.rng = random.Random(seed)

    def extract(self, rgb: np.ndarray) -> np.ndarray:
        return batch_extract_features(rgb, seed=self.rng.getrandbits(64))
