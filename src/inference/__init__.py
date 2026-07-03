"""
Inference Package
Handles PyTorch and ONNX Runtime inference
"""

from src.inference.pytorch_inference import PyTorchInference, Detection
from src.inference.onnx_inference import ONNXRuntimeInference

__all__ = ['PyTorchInference', 'ONNXRuntimeInference', 'Detection']
