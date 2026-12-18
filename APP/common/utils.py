"""
Utilities module - Helper functions untuk logging dan error handling
"""

import logging
import sys
from pathlib import Path
from datetime import datetime
from functools import wraps
import traceback

# Setup logging
LOG_DIR = Path(__file__).resolve().parents[2] / "logs"
LOG_DIR.mkdir(exist_ok=True)

LOG_FILE = LOG_DIR / f"app_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)


def log_function_call(func):
    """Decorator untuk logging function calls"""
    @wraps(func)
    def wrapper(*args, **kwargs):
        logger.info(f"Calling {func.__name__} with args={args}, kwargs={kwargs}")
        try:
            result = func(*args, **kwargs)
            logger.info(f"{func.__name__} completed successfully")
            return result
        except Exception as e:
            logger.error(f"Error in {func.__name__}: {str(e)}")
            logger.error(traceback.format_exc())
            raise
    return wrapper


def safe_execute(func, *args, default=None, **kwargs):
    """Execute function safely dengan fallback value"""
    try:
        return func(*args, **kwargs)
    except Exception as e:
        logger.error(f"Error executing {func.__name__}: {str(e)}")
        return default


def timer(func):
    """Decorator untuk mengukur execution time"""
    @wraps(func)
    def wrapper(*args, **kwargs):
        import time
        start = time.time()
        logger.info(f"Starting {func.__name__}")
        
        try:
            result = func(*args, **kwargs)
            elapsed = time.time() - start
            logger.info(f"{func.__name__} completed in {elapsed:.2f} seconds")
            return result
        except Exception as e:
            elapsed = time.time() - start
            logger.error(f"{func.__name__} failed after {elapsed:.2f} seconds: {str(e)}")
            raise
    return wrapper










def validate_image(image, min_size=32):
    """Validate image shape dan tipe"""
    if image is None:
        raise ValueError("Image cannot be None")
    
    if len(image.shape) not in [2, 3]:
        raise ValueError(f"Invalid image shape: {image.shape}")
    
    if image.shape[0] < min_size or image.shape[1] < min_size:
        raise ValueError(f"Image too small: {image.shape}. Minimum: {min_size}x{min_size}")
    
    return True


def validate_patch_params(patch_size, stride, image_shape):
    """Validate patching parameters"""
    h, w = image_shape[:2]
    
    if patch_size > h or patch_size > w:
        raise ValueError(f"Patch size ({patch_size}) larger than image ({h}x{w})")
    
    if stride <= 0 or stride > patch_size:
        raise ValueError(f"Invalid stride: {stride}. Must be > 0 and <= patch_size")
    
    return True


def format_size(size_bytes):
    """Format bytes to human readable size"""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f} TB"


def format_time(seconds):
    """Format seconds to human readable time"""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        return f"{seconds/60:.1f}m"
    else:
        return f"{seconds/3600:.1f}h"


def print_section(title, char="=", length=80):
    """Print formatted section header"""
    content = f" {title} "
    padding = (length - len(content)) // 2
    print(f"{char * padding}{content}{char * padding}")


def print_progress_bar(current, total, length=50):
    """Print progress bar"""
    percent = current / total
    filled = int(length * percent)
    bar = '█' * filled + '-' * (length - filled)
    print(f"\r|{bar}| {percent*100:.1f}% ({current}/{total})", end='')
