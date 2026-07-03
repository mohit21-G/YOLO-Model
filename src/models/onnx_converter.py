"""
ONNX Converter Module
Handles conversion of PyTorch YOLO11n model to ONNX format
"""

import logging
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ONNXConverter:
    """Converts PyTorch YOLO11n model to ONNX format"""
    
    def __init__(self, model_path: Path, output_path: Path):
        """
        Initialize ONNXConverter
        
        Args:
            model_path: Path to the PyTorch model file
            output_path: Path to save the ONNX model
        """
        self.model_path = model_path
        self.output_path = output_path
    
    def convert_to_onnx(self, imgsz: int = 640, dynamic: bool = False):
        """
        Convert PyTorch model to ONNX format
        
        Args:
            imgsz: Input image size (default: 640)
            dynamic: Enable dynamic axes for variable input sizes
            
        Raises:
            Exception: If conversion fails
        """
        try:
            logger.info(f"Converting PyTorch model to ONNX format")
            logger.info(f"Input: {self.model_path}")
            logger.info(f"Output: {self.output_path}")
            
            # Load PyTorch model
            from ultralytics import YOLO
            model = YOLO(str(self.model_path))
            
            # Export to ONNX
            model.export(
                format='onnx',
                imgsz=imgsz,
                dynamic=dynamic,
                simplify=True
            )
            
            # The export function saves to the same directory with .onnx extension
            # Move to our desired location if needed
            onnx_file = self.model_path.parent / "yolo11n.onnx"
            if onnx_file.exists() and str(onnx_file) != str(self.output_path):
                import shutil
                shutil.move(str(onnx_file), str(self.output_path))
            
            logger.info(f"ONNX model successfully saved to {self.output_path}")
            
        except Exception as e:
            logger.error(f"Failed to convert model to ONNX: {e}")
            raise Exception(f"ONNX conversion failed: {e}")
    
    def convert_if_needed(self, imgsz: int = 640, dynamic: bool = False) -> Path:
        """
        Convert to ONNX if the file doesn't already exist
        
        Args:
            imgsz: Input image size (default: 640)
            dynamic: Enable dynamic axes for variable input sizes
            
        Returns:
            Path: Path to the ONNX model file
        """
        if self.output_path.exists():
            logger.info(f"ONNX model already exists at {self.output_path}")
            return self.output_path
        else:
            self.convert_to_onnx(imgsz, dynamic)
            return self.output_path
