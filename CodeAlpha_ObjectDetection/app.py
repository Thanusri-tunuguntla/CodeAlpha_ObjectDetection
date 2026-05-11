import cv2
from ultralytics import YOLO
import cvzone

# Load YOLO Model
model = YOLO("yolov8n.pt")

# Open Webcam
cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()

    results = model(img, stream=True)

    for r in results:
        boxes = r.boxes

        for box in boxes:

            # Bounding Box
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            w, h = x2 - x1, y2 - y1

            # Draw Rectangle
            cvzone.cornerRect(img, (x1, y1, w, h))

            # Confidence
            conf = round(float(box.conf[0]), 2)

            # Class Name
            cls = int(box.cls[0])
            label = model.names[cls]

            cvzone.putTextRect(
                img,
                f'{label} {conf}',
                (max(0, x1), max(35, y1)),
                scale=1,
                thickness=1
            )

    cv2.imshow("Object Detection", img)

    # Press Q to Quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()