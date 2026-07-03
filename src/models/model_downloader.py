"""
Model Downloader Module
Handles downloading and loading YOLO11n.pt model
"""

import os
from pathlib import Path
from typing import Optional
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ModelDownloader:
    """Downloads and manages YOLO11n model files"""
    
    def __init__(self, model_dir: str = "src/models"):
        """
        Initialize ModelDownloader
        
        Args:
            model_dir: Directory to store model files
        """
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.model_path = self.model_dir / "yolo11n.pt"
        self.onnx_path = self.model_dir / "yolo11n.onnx"
    
    def check_model_exists(self) -> bool:
        """
        Check if PyTorch model already exists
        
        Returns:
            bool: True if model exists, False otherwise
        """
        return self.model_path.exists()
    
    def check_onnx_exists(self) -> bool:
        """
        Check if ONNX model already exists
        
        Returns:
            bool: True if ONNX model exists, False otherwise
        """
        return self.onnx_path.exists()
    
    def download_model(self) -> Path:
        """
        Download YOLO11n model using ultralytics
        
        Returns:
            Path: Path to the downloaded model
            
        Raises:
            Exception: If download fails
        """
        try:
            logger.info(f"Downloading YOLO11n model to {self.model_path}")
            
            # Use ultralytics to download the model
            from ultralytics import YOLO
            
            # Download model (this will automatically download if not present)
            model = YOLO('yolo11n.pt')
            
            # Save to our models directory
            model.save(str(self.model_path))
            
            logger.info(f"Model successfully downloaded to {self.model_path}")
            return self.model_path
            
        except Exception as e:
            logger.error(f"Failed to download model: {e}")
            raise Exception(f"Model download failed: {e}")
    
    def get_or_download_model(self) -> Path:
        """
        Get model path, downloading if necessary
        
        Returns:
            Path: Path to the model file
        """
        if self.check_model_exists():
            logger.info(f"Model already exists at {self.model_path}")
            return self.model_path
        else:
            return self.download_model()
    
    def get_model_path(self) -> Path:
        """
        Get the path to the PyTorch model
        
        Returns:
            Path: Path to the model file
        """
        return self.model_path
    
    def get_onnx_path(self) -> Path:
        """
        Get the path to the ONNX model
        
        Returns:
            Path: Path to the ONNX model file
        """
        return self.onnx_path
