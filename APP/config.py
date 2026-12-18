"""Konfigurasi terpusat aplikasi segmentasi sawit."""

from pathlib import Path  

APP_DIR = Path(__file__).resolve().parent  
PROJECT_DIR = APP_DIR.parent  
SAWIT_MLX_DIR = PROJECT_DIR.parent  



MODEL_PATH = "/Users/ghoziwaridi/PEMOGRAMAN/Python/penelitian/Sawit_MLX/FIKS BANGET CODINGAN/IMAGE ROI/OUTPUT/OUTPUT-A-E-J/best_model_custom_fold1.npz"
FEATURE_EXTRACTOR_PATH = PROJECT_DIR / "core" / "Feature_Extractor.py"
FEATURE_SOURCE_DIR = FEATURE_EXTRACTOR_PATH.parent
MODEL_SOURCE_PATH = PROJECT_DIR / "IMAGE ROI" / "SKENARIO" / "NeuralNetwork.py"

TILE_SIZE = 128  
CONTEXT_SIZE = 21  
NUM_CLASSES = 3  
INFERENCE_BATCH_SIZE = 8_192  
FEATURE_RANDOM_SEED = 42  

CLASS_NAMES = ("Background", "Green Channel", "Red Channel")  

CLASS_COLORS = {  
    0: (0, 0, 0),  
    1: (0, 255, 0),  
    2: (255, 0, 0),  
}  

PAGE_CONFIG = {  
    "page_title": "Segmentasi Kanal Sawit",  
    "page_icon": "🌴",  
    "layout": "wide",  
    "initial_sidebar_state": "expanded",  
}  
