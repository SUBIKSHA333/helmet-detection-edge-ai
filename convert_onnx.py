id="z7n7ow"
from ultralytics import YOLO

# Load trained model
model = YOLO("runs/detect/train-3/weights/best.pt")

# Export to ONNX with FP16
model.export(
    format="onnx",
    half=True
)

print("ONNX FP16 model exported successfully!")