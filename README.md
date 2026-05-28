# helmet-detection-edge-ai
# Helmet Detection Edge AI Project

## Overview
This project implements a real-time helmet detection system using YOLO Nano object detection and ONNX FP16 edge optimization.

## Features
- Real-time helmet detection
- ONNX FP16 optimized inference
- FPS monitoring
- Latency monitoring
- Webcam inference using OpenCV

## Technologies Used
- Python
- YOLO
- OpenCV
- ONNX Runtime
- Roboflow Dataset

## Model Performance

| Metric | FP32 Model | ONNX FP16 Model |
|---|---|---|
| Model Size | 5.4 MB | 2.8 MB |
| mAP50 | 86.5% | 84-85% |
| FPS | 18 FPS | 28 FPS |

## Files
- train_model.py
- convert_onnx.py
- live_inference.py

## Author
Subiksha GD
