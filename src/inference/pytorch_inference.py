"""
PyTorch Inference Module
Handles object detection using PyTorch YOLO11n model
"""

import time
from pathlib import Path
from typing import List, Dict, Tuple
import logging
import cv2
import numpy as np

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class Detection:
    """Represents a single detection result"""
    
    def __init__(self, class_id: int, class_name: str, confidence: float, bbox: List[float]):
        """
        Initialize Detection
        
        Args:
            class_id: Class ID from the model
            class_name: Human-readable class name
            confidence: Confidence score (0-1)
            bbox: Bounding box [x1, y1, x2, y2] in pixel coordinates
        """
        self.class_id = class_id
        self.class_name = class_name
        self.confidence = confidence
        self.bbox = bbox  # [x1, y1, x2, y2]
    
    def __repr__(self):
        return f"Detection(class={self.class_name}, conf={self.confidence:.3f}, bbox={self.bbox})"


class PyTorchInference:
    """Handles PyTorch-based YOLO11n inference"""
    
    def __init__(self, model_path: Path):
        """
        Initialize PyTorchInference
        
        Args:
            model_path: Path to the YOLO11n.pt model file
        """
        self.model_path = model_path
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load the YOLO11n model"""
        try:
            logger.info(f"Loading PyTorch model from {self.model_path}")
            from ultralytics import YOLO
            self.model = YOLO(str(self.model_path))
            logger.info("PyTorch model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load PyTorch model: {e}")
            raise
    
    def predict(self, image_path: Path, conf_threshold: float = 0.25) -> Tuple[List[Detection], float]:
        """
        Run object detection on an image
        
        Args:
            image_path: Path to the input image
            conf_threshold: Confidence threshold for filtering detections
            
        Returns:
            Tuple of (list of Detection objects, inference time in seconds)
        """
        try:
            logger.info(f"Running PyTorch inference on {image_path}")
            
            # Load image
            if not image_path.exists():
                raise FileNotFoundError(f"Image not found: {image_path}")
            
            # Run inference
            start_time = time.time()
            results = self.model(str(image_path), conf=conf_threshold, verbose=False)
            inference_time = time.time() - start_time
            
            # Parse results
            detections = []
            result = results[0]  # Get first result
            
            if result.boxes is not None:
                for box in result.boxes:
                    class_id = int(box.cls[0])
                    class_name = self.model.names[class_id]
                    confidence = float(box.conf[0])
                    
                    # Get bounding box coordinates (xyxy format)
                    bbox = box.xyxy[0].cpu().numpy().tolist()
                    bbox = [float(coord) for coord in bbox]
                    
                    detection = Detection(class_id, class_name, confidence, bbox)
                    detections.append(detection)
            
            logger.info(f"PyTorch inference completed in {inference_time:.4f}s, found {len(detections)} objects")
            return detections, inference_time
            
        except Exception as e:
            logger.error(f"PyTorch inference failed: {e}")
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
                
                # Draw bounding box
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Draw label with confidence
                label = f"{det.class_name}: {det.confidence:.2f}"
                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                
                # Draw label background
                cv2.rectangle(image, (x1, y1 - label_size[1] - 10), 
                             (x1 + label_size[0], y1), (0, 255, 0), -1)
                
                # Draw label text
                cv2.putText(image, label, (x1, y1 - 5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
            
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
        print("PYTORCH INFERENCE RESULTS")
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
