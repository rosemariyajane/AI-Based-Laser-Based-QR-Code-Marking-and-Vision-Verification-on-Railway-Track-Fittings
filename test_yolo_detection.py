
from ultralytics import YOLO
import cv2
import os

model = YOLO("models/best.pt")

image_path = "fishplate_qr_jpg_only/Clean_QR/FP002_clean.jpg"
image = cv2.imread(image_path)

if image is None:
    print("Image not found!")
    exit()

# Crop the central region for closer inspection
height, width = image.shape[:2]

x1 = int(width * 0.25)
y1 = int(height * 0.15)
x2 = int(width * 0.75)
y2 = int(height * 0.85)

close_view = image[y1:y2, x1:x2]

# Run YOLO on the closer view
results = model.predict(
    source=close_view,
    conf=0.25,
    verbose=False
)

for result in results:
    print("Detected objects:", len(result.boxes))

    for box in result.boxes:
        print("Coordinates:", box.xyxy[0].tolist())
        print("Confidence:", float(box.conf[0]))

        bx1, by1, bx2, by2 = map(int, box.xyxy[0])

        cv2.rectangle(
            close_view,
            (bx1, by1),
            (bx2, by2),
            (0, 255, 0),
            2
        )

os.makedirs("outputs/diagnostic", exist_ok=True)

cv2.imwrite("outputs/diagnostic/FP002_close_view.jpg", close_view)

print("Saved diagnostic image!")
