# YOLO11n Comparison Demo

This project compares YOLO11n object detection with PyTorch and ONNX Runtime, then saves the results and a short comparison report.

## What You Need

- Python 3.8 or newer
- `image.png` in the project root

## Install

```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```powershell
python main.py
```

## Output

The script creates an `output/` folder with:

- `pytorch_output.jpg` for PyTorch detections
- `onnx_output.jpg` for ONNX Runtime detections
- `comparison_report_*.txt` for the comparison summary

## Notes

- The model is downloaded automatically if it is missing.
- If you want to change settings, edit `main.py`.
