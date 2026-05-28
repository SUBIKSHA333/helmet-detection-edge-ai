id="l4nq8h"
import cv2
import time
from ultralytics import YOLO

# Load ONNX model
model = YOLO("runs/detect/train-3/weights/best.onnx")

# Open webcam
cap = cv2.VideoCapture(0)

prev_time = 0

while True:
    ret, frame = cap.read()

    if not ret:
        break

    start_time = time.time()

    # Run inference
    results = model(frame)

    end_time = time.time()

    # FPS
    fps = 1 / (end_time - prev_time) if prev_time != 0 else 0
    prev_time = end_time

    # Latency
    latency = (end_time - start_time) * 1000

    # Draw detections
    annotated_frame = results[0].plot()

    # Add FPS text
    cv2.putText(
        annotated_frame,
        f"FPS: {fps:.2f}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # Add latency text
    cv2.putText(
        annotated_frame,
        f"Latency: {latency:.2f} ms",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 255),
        2
    )

    # Save current frame temporarily
    cv2.imwrite("output_frame.jpg", annotated_frame)

    print(f"FPS: {fps:.2f} | Latency: {latency:.2f} ms")

    # Press Ctrl+C in terminal to stop
    id="u6j9dc"
    # Show live webcam window
    cv2.imshow("Helmet Detection", annotated_frame)

    print(f"FPS: {fps:.2f} | Latency: {latency:.2f} ms")

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    cap.release()
    cv2.destroyAllWindows()