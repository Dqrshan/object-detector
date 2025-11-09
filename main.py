from ultralytics import YOLO
import cv2
import time

model = YOLO("yolov9c_openvino_model/") # "yolo8m_openvino_model/" for higher FPS but lesser precision

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
cap.set(cv2.CAP_PROP_FPS, 60)

fps = 0
frames = 0
start = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.predict(
        source=frame,
        imgsz=640,
        conf=0.35,
        verbose=False
    )

    annotated = results[0].plot()

    frames += 1
    if time.time() - start >= 1:
        fps = frames
        frames = 0
        start = time.time()

    cv2.putText(annotated, f"FPS: {fps}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    cv2.imshow("YOLOv8m OpenVINO Detection", annotated)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
