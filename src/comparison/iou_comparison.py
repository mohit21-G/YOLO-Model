"""
IoU Comparison Module
Compares PyTorch and ONNX Runtime detections using Intersection over Union
"""

from typing import List, Tuple, Dict
from dataclasses import dataclass
import logging

from src.inference.pytorch_inference import Detection

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class MatchedPair:
    """Represents a matched pair of detections"""
    pytorch_det: Detection
    onnx_det: Detection
    iou: float


@dataclass
class ComparisonResult:
    """Result of comparing PyTorch and ONNX detections"""
    matched_pairs: List[MatchedPair]
    pytorch_unmatched: List[Detection]
    onnx_unmatched: List[Detection]
    avg_iou: float
    match_rate: float


class IoUComparator:
    """Compares detections from PyTorch and ONNX Runtime using IoU"""
    
    def __init__(self, iou_threshold: float = 0.5):
        """
        Initialize IoUComparator
        
        Args:
            iou_threshold: IoU threshold for considering detections as matched
        """
        self.iou_threshold = iou_threshold
    
    def calculate_iou(self, bbox1: List[float], bbox2: List[float]) -> float:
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
    
    def compare_detections(
        self, 
        pytorch_detections: List[Detection], 
        onnx_detections: List[Detection]
    ) -> ComparisonResult:
        """
        Compare PyTorch and ONNX detections
        
        Args:
            pytorch_detections: List of detections from PyTorch
            onnx_detections: List of detections from ONNX Runtime
            
        Returns:
            ComparisonResult object with matched and unmatched detections
        """
        logger.info(f"Comparing {len(pytorch_detections)} PyTorch detections with {len(onnx_detections)} ONNX detections")
        
        matched_pairs: List[MatchedPair] = []
        pytorch_matched = set()
        onnx_matched = set()
        
        # Greedy matching: find best matches for each PyTorch detection
        for i, pt_det in enumerate(pytorch_detections):
            best_iou = 0.0
            best_match_idx = -1
            
            for j, onnx_det in enumerate(onnx_detections):
                if j in onnx_matched:
                    continue
                
                # Only match if class is the same
                if pt_det.class_id != onnx_det.class_id:
                    continue
                
                iou = self.calculate_iou(pt_det.bbox, onnx_det.bbox)
                
                if iou > best_iou:
                    best_iou = iou
                    best_match_idx = j
            
            # If best match exceeds threshold, record it
            if best_match_idx >= 0 and best_iou >= self.iou_threshold:
                matched_pairs.append(MatchedPair(
                    pytorch_det=pt_det,
                    onnx_det=onnx_detections[best_match_idx],
                    iou=best_iou
                ))
                pytorch_matched.add(i)
                onnx_matched.add(best_match_idx)
        
        # Collect unmatched detections
        pytorch_unmatched = [det for i, det in enumerate(pytorch_detections) if i not in pytorch_matched]
        onnx_unmatched = [det for i, det in enumerate(onnx_detections) if i not in onnx_matched]
        
        # Calculate statistics
        avg_iou = sum(pair.iou for pair in matched_pairs) / len(matched_pairs) if matched_pairs else 0.0
        total_detections = len(pytorch_detections) + len(onnx_detections)
        match_rate = (2 * len(matched_pairs) / total_detections) if total_detections > 0 else 0.0
        
        logger.info(f"Found {len(matched_pairs)} matched pairs, {len(pytorch_unmatched)} PyTorch unmatched, {len(onnx_unmatched)} ONNX unmatched")
        logger.info(f"Average IoU: {avg_iou:.4f}, Match rate: {match_rate:.4f}")
        
        return ComparisonResult(
            matched_pairs=matched_pairs,
            pytorch_unmatched=pytorch_unmatched,
            onnx_unmatched=onnx_unmatched,
            avg_iou=avg_iou,
            match_rate=match_rate
        )
    
    def print_comparison(self, result: ComparisonResult):
        """
        Print comparison results to console
        
        Args:
            result: ComparisonResult object
        """
        print("\n" + "="*60)
        print("DETECTION COMPARISON (PyTorch vs ONNX Runtime)")
        print("="*60)
        print(f"IoU Threshold: {self.iou_threshold}")
        print(f"Matched Pairs: {len(result.matched_pairs)}")
        print(f"PyTorch Unmatched: {len(result.pytorch_unmatched)}")
        print(f"ONNX Unmatched: {len(result.onnx_unmatched)}")
        print(f"Average IoU: {result.avg_iou:.4f}")
        print(f"Match Rate: {result.match_rate:.4f}")
        print("-"*60)
        
        if result.matched_pairs:
            print("\nMATCHED PAIRS:")
            print(f"{'Class':<20} {'PyTorch Conf':<15} {'ONNX Conf':<15} {'IoU':<10}")
            print("-"*60)
            for i, pair in enumerate(result.matched_pairs, 1):
                print(f"{i}. {pair.pytorch_det.class_name:<18} {pair.pytorch_det.confidence:.4f}      "
                      f"{pair.onnx_det.confidence:.4f}      {pair.iou:.4f}")
        
        if result.pytorch_unmatched:
            print("\nPYTORCH UNMATCHED (only in PyTorch):")
            print(f"{'Class':<20} {'Confidence':<12} {'BBox':<25}")
            print("-"*60)
            for i, det in enumerate(result.pytorch_unmatched, 1):
                bbox_str = f"[{det.bbox[0]:.1f}, {det.bbox[1]:.1f}, {det.bbox[2]:.1f}, {det.bbox[3]:.1f}]"
                print(f"{i}. {det.class_name:<18} {det.confidence:.4f}      {bbox_str}")
        
        if result.onnx_unmatched:
            print("\nONNX UNMATCHED (only in ONNX):")
            print(f"{'Class':<20} {'Confidence':<12} {'BBox':<25}")
            print("-"*60)
            for i, det in enumerate(result.onnx_unmatched, 1):
                bbox_str = f"[{det.bbox[0]:.1f}, {det.bbox[1]:.1f}, {det.bbox[2]:.1f}, {det.bbox[3]:.1f}]"
                print(f"{i}. {det.class_name:<18} {det.confidence:.4f}      {bbox_str}")
        
        print("="*60 + "\n")
