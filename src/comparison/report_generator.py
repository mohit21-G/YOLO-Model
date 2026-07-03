"""
Report Generator Module
Generates detailed comparison reports between PyTorch and ONNX Runtime detections
"""

from pathlib import Path
from typing import List
from datetime import datetime
import logging

from src.comparison.iou_comparison import ComparisonResult, MatchedPair
from src.inference.pytorch_inference import Detection

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ReportGenerator:
    """Generates detailed comparison reports"""
    
    def __init__(self, output_dir: Path = "output"):
        """
        Initialize ReportGenerator
        
        Args:
            output_dir: Directory to save reports
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def generate_report(
        self,
        comparison_result: ComparisonResult,
        pytorch_time: float,
        onnx_time: float,
        image_path: Path
    ) -> Path:
        """
        Generate a detailed comparison report
        
        Args:
            comparison_result: Result from IoU comparison
            pytorch_time: PyTorch inference time
            onnx_time: ONNX Runtime inference time
            image_path: Path to the input image
            
        Returns:
            Path to the generated report file
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = self.output_dir / f"comparison_report_{timestamp}.txt"
        
        with open(report_path, 'w') as f:
            f.write("="*80 + "\n")
            f.write("YOLO11n DETECTION COMPARISON REPORT\n")
            f.write("PyTorch vs ONNX Runtime\n")
            f.write("="*80 + "\n\n")
            
            # Metadata
            f.write("METADATA\n")
            f.write("-"*80 + "\n")
            f.write(f"Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Input Image: {image_path}\n")
            f.write(f"Image Size: {self._get_image_size(image_path)}\n")
            f.write("\n")
            
            # Performance comparison
            f.write("PERFORMANCE COMPARISON\n")
            f.write("-"*80 + "\n")
            f.write(f"PyTorch Inference Time: {pytorch_time:.4f} seconds\n")
            f.write(f"ONNX Runtime Inference Time: {onnx_time:.4f} seconds\n")
            speedup = pytorch_time / onnx_time if onnx_time > 0 else 0
            f.write(f"Speedup (PyTorch/ONNX): {speedup:.2f}x\n")
            f.write("\n")
            
            # Detection counts
            f.write("DETECTION COUNTS\n")
            f.write("-"*80 + "\n")
            f.write(f"PyTorch Detections: {len(comparison_result.matched_pairs) + len(comparison_result.pytorch_unmatched)}\n")
            f.write(f"ONNX Runtime Detections: {len(comparison_result.matched_pairs) + len(comparison_result.onnx_unmatched)}\n")
            f.write(f"Matched Pairs: {len(comparison_result.matched_pairs)}\n")
            f.write(f"PyTorch Unmatched: {len(comparison_result.pytorch_unmatched)}\n")
            f.write(f"ONNX Unmatched: {len(comparison_result.onnx_unmatched)}\n")
            f.write("\n")
            
            # IoU statistics
            f.write("IOU STATISTICS\n")
            f.write("-"*80 + "\n")
            f.write(f"Average IoU (matched pairs): {comparison_result.avg_iou:.4f}\n")
            f.write(f"Match Rate: {comparison_result.match_rate:.4f}\n")
            f.write("\n")
            
            # Matched pairs comparison
            f.write("MATCHED PAIRS COMPARISON\n")
            f.write("-"*80 + "\n")
            f.write(f"{'#':<4} {'Class':<20} {'PyTorch Conf':<15} {'ONNX Conf':<15} {'IoU':<10} {'BBox Diff (px)':<15}\n")
            f.write("-"*80 + "\n")
            
            for i, pair in enumerate(comparison_result.matched_pairs, 1):
                bbox_diff = self._calculate_bbox_diff(pair.pytorch_det.bbox, pair.onnx_det.bbox)
                f.write(f"{i:<4} {pair.pytorch_det.class_name:<20} "
                       f"{pair.pytorch_det.confidence:<15.4f} {pair.onnx_det.confidence:<15.4f} "
                       f"{pair.iou:<10.4f} {bbox_diff:<15}\n")
            
            if not comparison_result.matched_pairs:
                f.write("No matched pairs found.\n")
            
            f.write("\n")
            
            # Unmatched PyTorch detections
            f.write("UNMATCHED PYTORCH DETECTIONS (only in PyTorch)\n")
            f.write("-"*80 + "\n")
            f.write(f"{'#':<4} {'Class':<20} {'Confidence':<12} {'BBox (x1,y1,x2,y2)':<30}\n")
            f.write("-"*80 + "\n")
            
            for i, det in enumerate(comparison_result.pytorch_unmatched, 1):
                bbox_str = f"[{det.bbox[0]:.1f}, {det.bbox[1]:.1f}, {det.bbox[2]:.1f}, {det.bbox[3]:.1f}]"
                f.write(f"{i:<4} {det.class_name:<20} {det.confidence:<12.4f} {bbox_str:<30}\n")
            
            if not comparison_result.pytorch_unmatched:
                f.write("No unmatched PyTorch detections.\n")
            
            f.write("\n")
            
            # Unmatched ONNX detections
            f.write("UNMATCHED ONNX DETECTIONS (only in ONNX Runtime)\n")
            f.write("-"*80 + "\n")
            f.write(f"{'#':<4} {'Class':<20} {'Confidence':<12} {'BBox (x1,y1,x2,y2)':<30}\n")
            f.write("-"*80 + "\n")
            
            for i, det in enumerate(comparison_result.onnx_unmatched, 1):
                bbox_str = f"[{det.bbox[0]:.1f}, {det.bbox[1]:.1f}, {det.bbox[2]:.1f}, {det.bbox[3]:.1f}]"
                f.write(f"{i:<4} {det.class_name:<20} {det.confidence:<12.4f} {bbox_str:<30}\n")
            
            if not comparison_result.onnx_unmatched:
                f.write("No unmatched ONNX detections.\n")
            
            f.write("\n")
            
            # Summary
            f.write("SUMMARY\n")
            f.write("-"*80 + "\n")
            f.write(f"Total comparisons: {len(comparison_result.matched_pairs) + len(comparison_result.pytorch_unmatched) + len(comparison_result.onnx_unmatched)}\n")
            f.write(f"Detection agreement: {comparison_result.match_rate * 100:.2f}%\n")
            
            if comparison_result.matched_pairs:
                f.write(f"Average confidence difference: {self._avg_conf_diff(comparison_result.matched_pairs):.4f}\n")
                f.write(f"Average bbox difference: {self._avg_bbox_diff(comparison_result.matched_pairs):.2f} pixels\n")
            
            f.write("\n")
            f.write("="*80 + "\n")
            f.write("END OF REPORT\n")
            f.write("="*80 + "\n")
        
        logger.info(f"Comparison report saved to {report_path}")
        return report_path
    
    def _get_image_size(self, image_path: Path) -> str:
        """Get image dimensions"""
        try:
            import cv2
            img = cv2.imread(str(image_path))
            if img is not None:
                return f"{img.shape[1]}x{img.shape[0]} (width x height)"
        except:
            pass
        return "Unknown"
    
    def _calculate_bbox_diff(self, bbox1: List[float], bbox2: List[float]) -> str:
        """Calculate average pixel difference between bounding boxes"""
        diff = sum(abs(a - b) for a, b in zip(bbox1, bbox2)) / 4
        return f"{diff:.2f}"
    
    def _avg_conf_diff(self, matched_pairs: List[MatchedPair]) -> float:
        """Calculate average confidence difference between matched pairs"""
        if not matched_pairs:
            return 0.0
        total_diff = sum(abs(pair.pytorch_det.confidence - pair.onnx_det.confidence) for pair in matched_pairs)
        return total_diff / len(matched_pairs)
    
    def _avg_bbox_diff(self, matched_pairs: List[MatchedPair]) -> float:
        """Calculate average bounding box difference in pixels"""
        if not matched_pairs:
            return 0.0
        total_diff = sum(
            sum(abs(a - b) for a, b in zip(pair.pytorch_det.bbox, pair.onnx_det.bbox)) / 4
            for pair in matched_pairs
        )
        return total_diff / len(matched_pairs)
