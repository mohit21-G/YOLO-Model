"""
ONNX Runtime Inference Module
Handles object detection using ONNX Runtime with YOLO11n ONNX model
"""

import time
from pathlib import Path
from typing import List, Dict, Tuple
import logging
import cv2
import numpy as np
import onnxruntime as ort

# Import Detection from pytorch_inference for consistency
from src.inference.pytorch_inference import Detection

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ONNXRuntimeInference:
    """Handles ONNX Runtime-based YOLO11n inference"""
    
    # COCO class names for YOLO models
    COCO_CLASSES = [
        'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
        'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
        'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
        'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
        'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
        'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
        'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
        'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
        'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator',
        'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
    ]
    
    def __init__(self, onnx_path: Path, conf_threshold: float = 0.25, iou_threshold: float = 0.45):
        """
        Initialize ONNXRuntimeInference
        
        Args:
            onnx_path: Path to the ONNX model file
            conf_threshold: Confidence threshold for filtering detections
            iou_threshold: IoU threshold for NMS
        """
        self.onnx_path = onnx_path
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.session = None
        self.input_name = None
        self.output_names = None
        self.input_shape = None
        self._load_model()
    
    def _load_model(self):
        """Load the ONNX model with ONNX Runtime"""
        try:
            logger.info(f"Loading ONNX model from {self.onnx_path}")
            
            # Create ONNX Runtime session
            self.session = ort.InferenceSession(
                str(self.onnx_path),
                providers=['CPUExecutionProvider']  # Use CPU, can change to CUDAExecutionProvider for GPU
            )
            
            # Get input and output info
            self.input_name = self.session.get_inputs()[0].name
            self.output_names = [output.name for output in self.session.get_outputs()]
            self.input_shape = self.session.get_inputs()[0].shape
            
            logger.info(f"ONNX model loaded successfully")
            logger.info(f"Input name: {self.input_name}, shape: {self.input_shape}")
            logger.info(f"Output names: {self.output_names}")
            
        except Exception as e:
            logger.error(f"Failed to load ONNX model: {e}")
            raise
    
    def _preprocess_image(self, image_path: Path) -> Tuple[np.ndarray, Tuple[int, int]]:
        """
        Preprocess image for ONNX inference
        
        Args:
            image_path: Path to the input image
            
        Returns:
            Tuple of (preprocessed image array, original image size)
        """
        # Read image
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Failed to load image: {image_path}")
        
        original_size = (image.shape[1], image.shape[0])  # (width, height)
        
        # Resize to model input size
        input_size = (self.input_shape[2], self.input_shape[3])  # (width, height)
        resized = cv2.resize(image, input_size)
        
        # Convert BGR to RGB
        resized = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        
        # Normalize to [0, 1] and convert to CHW format
        resized = resized.astype(np.float32) / 255.0
        resized = resized.transpose(2, 0, 1)  # HWC to CHW
        
        # Add batch dimension
        resized = np.expand_dims(resized, axis=0)
        
        return resized, original_size
    
    def _postprocess_output(self, output: np.ndarray, original_size: Tuple[int, int]) -> List[Detection]:
        """
        Postprocess ONNX model output to detections
        
        Args:
            output: Raw output from ONNX model
            original_size: Original image size (width, height)
            
        Returns:
            List of Detection objects
        """
        detections = []
        
        # YOLO11 output format: [batch, 84, 8400] where 84 = 4 (bbox) + 80 (classes)
        # Transpose to [batch, 8400, 84]
        output = output[0].transpose(1, 0)  # [8400, 84]
        
        orig_width, orig_height = original_size
        input_width, input_height = self.input_shape[2], self.input_shape[3]
        
        # Scale factors
        scale_x = orig_width / input_width
        scale_y = orig_height / input_height
        
        for detection in output:
            # Extract bbox (center_x, center_y, width, height)
            cx, cy, w, h = detection[:4]
            
            # Convert to corner coordinates
            x1 = (cx - w / 2) * scale_x
            y1 = (cy - h / 2) * scale_y
            x2 = (cx + w / 2) * scale_x
            y2 = (cy + h / 2) * scale_y
            
            # Get class probabilities
            class_probs = detection[4:]
            class_id = int(np.argmax(class_probs))
            confidence = float(class_probs[class_id])
            
            # Filter by confidence threshold
            if confidence >= self.conf_threshold:
                class_name = self.COCO_CLASSES[class_id] if class_id < len(self.COCO_CLASSES) else f"class_{class_id}"
                bbox = [x1, y1, x2, y2]
                detections.append(Detection(class_id, class_name, confidence, bbox))
        
        # Apply NMS
        detections = self._nms(detections)
        
        return detections
    
    def _nms(self, detections: List[Detection]) -> List[Detection]:
        """
        Apply Non-Maximum Suppression to detections
        
        Args:
            detections: List of Detection objects
            
        Returns:
            Filtered list of detections
        """
        if not detections:
            return detections
        
        # Sort by confidence (descending)
        detections.sort(key=lambda x: x.confidence, reverse=True)
        
        keep = []
        while detections:
            # Keep the detection with highest confidence
            current = detections.pop(0)
            keep.append(current)
            
            # Remove detections with high IoU
            filtered = []
            for det in detections:
                iou = self._calculate_iou(current.bbox, det.bbox)
                if iou < self.iou_threshold:
                    filtered.append(det)
            detections = filtered
        
        return keep
    
    def _calculate_iou(self, bbox1: List[float], bbox2: List[float]) -> float:
        """
        Calculate Intersection over Union (IoU) between two bounding boxes
        
        Args:
            bbox1: First bounding box [x1, y1, x2, y2]
            bbox2: Second bounding box [x1, y1, x2, y2]
            
        Returns:
            IoU value (0-1)
        """
        # Calculate intersection
        x1_inter = max(bbox1[0], bbox2[0])
        y1_inter = max(bbox1[1], bbox2[1])
        x2_inter = min(bbox1[2], bbox2[2])
        y2_inter = min(bbox1[3], bbox2[3])
        
        if x2_inter <= x1_inter or y2_inter <= y1_inter:
            return 0.0
        
        inter_area = (x2_inter - x1_inter) * (y2_inter - y1_inter)
        
        # Calculate union
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        union_area = area1 + area2 - inter_area
        
        return inter_area / union_area if union_area > 0 else 0.0
    
    def predict(self, image_path: Path) -> Tuple[List[Detection], float]:
        """
        Run object detection on an image
        
        Args:
            image_path: Path to the input image
            
        Returns:
            Tuple of (list of Detection objects, inference time in seconds)
        """
        try:
            logger.info(f"Running ONNX Runtime inference on {image_path}")
            
            if not image_path.exists():
                raise FileNotFoundError(f"Image not found: {image_path}")
            
            # Preprocess image
            input_tensor, original_size = self._preprocess_image(image_path)
            
            # Run inference
            start_time = time.time()
            outputs = self.session.run(self.output_names, {self.input_name: input_tensor})
            inference_time = time.time() - start_time
            
            # Postprocess output
            detections = self._postprocess_output(outputs[0], original_size)
            
            logger.info(f"ONNX Runtime inference completed in {inference_time:.4f}s, found {len(detections)} objects")
            return detections, inference_time
            
        except Exception as e:
            logger.error(f"ONNX Runtime inference failed: {e}")
            raise
    
    def annotate_image(self, image_path: Path, detections: List[Detection], output_path: Path):
        """
        Draw detection results on image and save
        
        Args:
            image_path: Path to the input image
            detections: List of Detection objects
            output_path: Path to save the annotated image
        """
        try:
            # Load image
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f"Failed to load image: {image_path}")
            
            # Draw detections
            for det in detections:
                x1, y1, x2, y2 = [int(coord) for coord in det.bbox]
                
                # Draw bounding box (use different color to distinguish from PyTorch)
                cv2.rectangle(image, (x1, y1), (x2, y2), (255, 0, 0), 2)
                
                # Draw label with confidence
                label = f"{det.class_name}: {det.confidence:.2f}"
                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                
                # Draw label background
                cv2.rectangle(image, (x1, y1 - label_size[1] - 10), 
                             (x1 + label_size[0], y1), (255, 0, 0), -1)
                
                # Draw label text
                cv2.putText(image, label, (x1, y1 - 5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            
            # Save annotated image
            output_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(output_path), image)
            logger.info(f"Annotated image saved to {output_path}")
            
        except Exception as e:
            logger.error(f"Failed to annotate image: {e}")
            raise
    
    def print_detections(self, detections: List[Detection], inference_time: float):
        """
        Print detection results to console
        
        Args:
            detections: List of Detection objects
            inference_time: Inference time in seconds
        """
        print("\n" + "="*60)
        print("ONNX RUNTIME INFERENCE RESULTS")
        print("="*60)
        print(f"Inference Time: {inference_time:.4f} seconds")
        print(f"Number of Detections: {len(detections)}")
        print("-"*60)
        
        if detections:
            print(f"{'Class':<20} {'Confidence':<12} {'BBox (x1,y1,x2,y2)':<25}")
            print("-"*60)
            for i, det in enumerate(detections, 1):
                bbox_str = f"[{det.bbox[0]:.1f}, {det.bbox[1]:.1f}, {det.bbox[2]:.1f}, {det.bbox[3]:.1f}]"
                print(f"{i}. {det.class_name:<18} {det.confidence:.4f}      {bbox_str}")
        else:
            print("No objects detected.")
        
        print("="*60 + "\n")
