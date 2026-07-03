"""
Test Image Generator
Creates a simple test image for YOLO11n detection testing
"""

import cv2
import numpy as np
from pathlib import Path


def create_test_image(output_path: Path = "image.png"):
    """
    Create a simple test image with various shapes for object detection
    
    Args:
        output_path: Path to save the test image
    """
    # Create a blank white image (640x480)
    image = np.ones((480, 640, 3), dtype=np.uint8) * 255
    
    # Draw some colored rectangles (simulating objects)
    # Red rectangle
    cv2.rectangle(image, (50, 50), (150, 200), (0, 0, 255), -1)
    
    # Blue rectangle
    cv2.rectangle(image, (200, 100), (350, 300), (255, 0, 0), -1)
    
    # Green rectangle
    cv2.rectangle(image, (400, 50), (550, 250), (0, 255, 0), -1)
    
    # Yellow rectangle
    cv2.rectangle(image, (100, 300), (250, 450), (0, 255, 255), -1)
    
    # Purple rectangle
    cv2.rectangle(image, (300, 350), (500, 450), (255, 0, 255), -1)
    
    # Add some circles
    cv2.circle(image, (100, 100), 30, (128, 0, 128), -1)
    cv2.circle(image, (500, 350), 40, (0, 128, 128), -1)
    
    # Add text
    cv2.putText(image, "Test Image", (250, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    
    # Save the image
    cv2.imwrite(str(output_path), image)
    print(f"Test image created and saved to: {output_path}")


if __name__ == "__main__":
    create_test_image()
