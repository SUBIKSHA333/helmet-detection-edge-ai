from ultralytics import YOLO

model = YOLO("yolo11n.pt")

model.train(
    data="dataset/Hardhat.v1i.yolov8/data.yaml",
    epochs=3,
    imgsz=320,
    batch=4,
    device="cpu"
)