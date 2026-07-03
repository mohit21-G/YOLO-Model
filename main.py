"""
Main Entry Point for YOLO11n Object Detection Comparison
Runs PyTorch and ONNX Runtime inference and generates comparison report
"""

import sys
import logging
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from src.models.model_downloader import ModelDownloader
from src.models.onnx_converter import ONNXConverter
from src.models.onnx_validator import ONNXValidator
from src.inference.pytorch_inference import PyTorchInference
from src.inference.onnx_inference import ONNXRuntimeInference
from src.comparison.iou_comparison import IoUComparator
from src.comparison.report_generator import ReportGenerator

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Main execution function"""
    print("\n" + "="*80)
    print("YOLO11n Object Detection - PyTorch vs ONNX Runtime Comparison")
    print("="*80 + "\n")
    
    # Configuration
    IMAGE_PATH = Path("image.png")
    OUTPUT_DIR = Path("output")
    CONF_THRESHOLD = 0.25
    IOU_THRESHOLD = 0.5
    
    try:
        # Step 1: Download/Load Model
        print("Step 1: Downloading/Loading YOLO11n model...")
        downloader = ModelDownloader()
        model_path = downloader.get_or_download_model()
        onnx_path = downloader.get_onnx_path()
        print(f"Model path: {model_path}\n")
        
        # Step 2: PyTorch Inference
        print("Step 2: Running PyTorch inference...")
        pytorch_inference = PyTorchInference(model_path)
        pytorch_detections, pytorch_time = pytorch_inference.predict(IMAGE_PATH, CONF_THRESHOLD)
        pytorch_inference.print_detections(pytorch_detections, pytorch_time)
        
        # Save PyTorch annotated image
        pytorch_output = OUTPUT_DIR / "pytorch_output.jpg"
        pytorch_inference.annotate_image(IMAGE_PATH, pytorch_detections, pytorch_output)
        print(f"PyTorch annotated image saved to: {pytorch_output}\n")
        
        # Step 3: Convert to ONNX
        print("Step 3: Converting model to ONNX format...")
        converter = ONNXConverter(model_path, onnx_path)
        onnx_path = converter.convert_if_needed(imgsz=640, dynamic=False)
        print(f"ONNX model saved to: {onnx_path}\n")
        
        # Step 4: Validate ONNX Model
        print("Step 4: Validating ONNX model...")
        validator = ONNXValidator(onnx_path)
        if not validator.validate():
            raise Exception("ONNX model validation failed")
        print("ONNX model validation passed\n")
        
        # Step 5: ONNX Runtime Inference
        print("Step 5: Running ONNX Runtime inference...")
        onnx_inference = ONNXRuntimeInference(onnx_path, CONF_THRESHOLD)
        onnx_detections, onnx_time = onnx_inference.predict(IMAGE_PATH)
        onnx_inference.print_detections(onnx_detections, onnx_time)
        
        # Save ONNX annotated image
        onnx_output = OUTPUT_DIR / "onnx_output.jpg"
        onnx_inference.annotate_image(IMAGE_PATH, onnx_detections, onnx_output)
        print(f"ONNX annotated image saved to: {onnx_output}\n")
        
        # Step 6: Compare Detections
        print("Step 6: Comparing PyTorch and ONNX detections...")
        comparator = IoUComparator(iou_threshold=IOU_THRESHOLD)
        comparison_result = comparator.compare_detections(pytorch_detections, onnx_detections)
        comparator.print_comparison(comparison_result)
        
        # Step 7: Generate Report
        print("Step 7: Generating comparison report...")
        report_generator = ReportGenerator(OUTPUT_DIR)
        report_path = report_generator.generate_report(
            comparison_result,
            pytorch_time,
            onnx_time,
            IMAGE_PATH
        )
        print(f"Comparison report saved to: {report_path}\n")
        
        # Final Summary
        print("="*80)
        print("EXECUTION SUMMARY")
        print("="*80)
        print(f"Input Image: {IMAGE_PATH}")
        print(f"PyTorch Detections: {len(pytorch_detections)}")
        print(f"ONNX Runtime Detections: {len(onnx_detections)}")
        print(f"Matched Pairs: {len(comparison_result.matched_pairs)}")
        print(f"Average IoU: {comparison_result.avg_iou:.4f}")
        print(f"PyTorch Inference Time: {pytorch_time:.4f}s")
        print(f"ONNX Runtime Inference Time: {onnx_time:.4f}s")
        speedup = pytorch_time / onnx_time if onnx_time > 0 else 0
        print(f"Speedup: {speedup:.2f}x")
        print(f"\nOutput files:")
        print(f"  - PyTorch annotated: {pytorch_output}")
        print(f"  - ONNX annotated: {onnx_output}")
        print(f"  - Comparison report: {report_path}")
        print("="*80 + "\n")
        
        logger.info("Pipeline completed successfully")
        return 0
        
    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        print(f"\nError: {e}")
        print(f"Please ensure '{IMAGE_PATH}' exists in the project directory.")
        return 1
        
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())
