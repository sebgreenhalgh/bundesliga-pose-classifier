#Final
#Package initialization file for the `src` module.

import logging

#Set up
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
logger.info("Initializing Bundesliga AI Hackathon package...")

#Lazy imports for large models
try:
    from .model import Model
    from .trainer import Trainer
except ImportError as e:
    logger.error(f"Error importing core modules: {e}")

try:
    from .data_loader import load_data
except ImportError as e:
    logger.warning(f"Data loader import failed: {e}")

try:
    from .utils import (
        check_directory,
        resize_image,
        getImageTensor,
        getImgPaths,
        getTensorList,
        getStackedTensorFromFolder,
        getDataFromFolder,
        getAllDataFromPath,
        getAllTensorDataFromPath,
        convertClassesToTensor
    )
except ImportError as e:
    logger.warning(f"Utils module import failed: {e}")

__all__ = [
    "Model",
    "Trainer",
    "load_data",
    "check_directory",
    "resize_image",
    "getImageTensor",
    "getImgPaths",
    "getTensorList",
    "getStackedTensorFromFolder",
    "getDataFromFolder",
    "getAllDataFromPath",
    "getAllTensorDataFromPath",
    "convertClassesToTensor"
]

logger.info("Bundesliga AI Hackathon package initialized successfully.")
