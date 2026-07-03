"""
ONNX Validator Module
Validates ONNX model structure and compatibility
"""

import logging
from pathlib import Path
import onnx
from onnx import checker, shape_inference

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ONNXValidator:
    """Validates ONNX model structure and compatibility"""
    
    def __init__(self, onnx_path: Path):
        """
        Initialize ONNXValidator
        
        Args:
            onnx_path: Path to the ONNX model file
        """
        self.onnx_path = onnx_path
        self.model = None
    
    def load_model(self):
        """Load the ONNX model"""
        try:
            logger.info(f"Loading ONNX model from {self.onnx_path}")
            self.model = onnx.load(str(self.onnx_path))
            logger.info("ONNX model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load ONNX model: {e}")
            raise
    
    def check_model(self) -> bool:
        """
        Check if the ONNX model is valid
        
        Returns:
            bool: True if model is valid, False otherwise
        """
        try:
            if self.model is None:
                self.load_model()
            
            logger.info("Checking ONNX model validity...")
            checker.check_model(self.model)
            logger.info("ONNX model is valid")
            return True
            
        except Exception as e:
            logger.error(f"ONNX model validation failed: {e}")
            return False
    
    def infer_shapes(self):
        """Perform shape inference on the model"""
        try:
            if self.model is None:
                self.load_model()
            
            logger.info("Performing shape inference...")
            self.model = shape_inference.infer_shapes(self.model)
            logger.info("Shape inference completed")
            
        except Exception as e:
            logger.error(f"Shape inference failed: {e}")
            raise
    
    def print_model_info(self):
        """Print information about the ONNX model"""
        try:
            if self.model is None:
                self.load_model()
            
            print("\n" + "="*60)
            print("ONNX MODEL INFORMATION")
            print("="*60)
            print(f"Model Path: {self.onnx_path}")
            print(f"IR Version: {self.model.ir_version}")
            print(f"Producer Name: {self.model.producer_name}")
            print(f"Producer Version: {self.model.producer_version}")
            print(f"Graph Name: {self.model.graph.name}")
            
            print("\nInputs:")
            for input_tensor in self.model.graph.input:
                print(f"  - {input_tensor.name}: {self._get_tensor_shape(input_tensor)}")
            
            print("\nOutputs:")
            for output_tensor in self.model.graph.output:
                print(f"  - {output_tensor.name}: {self._get_tensor_shape(output_tensor)}")
            
            print(f"\nNumber of Nodes: {len(self.model.graph.node)}")
            print("="*60 + "\n")
            
        except Exception as e:
            logger.error(f"Failed to print model info: {e}")
            raise
    
    def _get_tensor_shape(self, tensor_info):
        """
        Get the shape of a tensor
        
        Args:
            tensor_info: ONNX tensor info object
            
        Returns:
            str: String representation of the tensor shape
        """
        shape = []
        for dim in tensor_info.type.tensor_type.shape.dim:
            if dim.dim_value:
                shape.append(str(dim.dim_value))
            else:
                shape.append(dim.dim_param if dim.dim_param else "?")
        return f"[{', '.join(shape)}]"
    
    def validate(self) -> bool:
        """
        Perform full validation of the ONNX model
        
        Returns:
            bool: True if validation passes, False otherwise
        """
        try:
            logger.info("Starting ONNX model validation...")
            
            # Load model
            self.load_model()
            
            # Check model validity
            if not self.check_model():
                return False
            
            # Perform shape inference
            self.infer_shapes()
            
            # Print model info
            self.print_model_info()
            
            logger.info("ONNX model validation completed successfully")
            return True
            
        except Exception as e:
            logger.error(f"ONNX model validation failed: {e}")
            return False
