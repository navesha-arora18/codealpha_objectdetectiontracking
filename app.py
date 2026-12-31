import cv2
from ultralytics import YOLO

model = YOLO("yolo11n.pt")  # downloads on first run
cap = cv2.VideoCapture(0)   # 0 = webcam, or "video.mp4"

if not cap.isOpened():
    raise SystemExit("Could not open the camera or video.")

while True:
    ok, frame = cap.read()
    if not ok:
        break
    results = model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False)
    cv2.imshow("Object Tracking - press q to quit", results[0].plot())
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
