
from ultralytics import YOLO
import cv2
import os

# Load trained YOLO model
model = YOLO("models/best.pt")

# Input image
image_path = "fishplate_qr_jpg_only/Clean_QR/FP002_clean.jpg"
image = cv2.imread(image_path)

if image is None:
    print("ERROR: Image not found!")
    exit()

height, width = image.shape[:2]
image_area = height * width

# Initialize OpenCV QR detector
qr_detector = cv2.QRCodeDetector()

# Run YOLO detection
results = model.predict(image, conf=0.25, verbose=False)

output = image.copy()
qr_found_by_yolo = False
decoded_data = ""
qr_points = None

for result in results:

    for box in result.boxes:

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        confidence = float(box.conf[0])

        box_area = max(0, x2-x1) * max(0, y2-y1)
        area_ratio = box_area / image_area

        print("YOLO confidence:", round(confidence, 4))
        print("YOLO box area ratio:", round(area_ratio, 4))

        # Check whether YOLO box is reasonably sized
        if 0 < area_ratio < 0.50:

            qr_crop = image[y1:y2, x1:x2]

            data, points, _ = qr_detector.detectAndDecode(qr_crop)

            if data:
                decoded_data = data
                qr_found_by_yolo = True

                cv2.rectangle(
                    output, (x1, y1), (x2, y2),
                    (0, 255, 0), 3
                )

                print("QR processed using YOLO crop.")
                break

        else:
            print("YOLO box is too large or invalid.")

    if qr_found_by_yolo:
        break

# OpenCV fallback if YOLO box is inaccurate
if not qr_found_by_yolo:

    print("Using OpenCV full-image detection...")

    decoded_data, qr_points, _ = qr_detector.detectAndDecode(image)

    if qr_points is not None:

        qr_points = qr_points[0].astype(int)

        cv2.polylines(
            output,
            [qr_points],
            True,
            (0, 255, 0),
            3
        )

# Final decision
if decoded_data:

    print("\n========== FINAL RESULT ==========")
    print("ACCEPT")
    print("Decoded QR content:", decoded_data)

else:

    print("\n========== FINAL RESULT ==========")
    print("REJECT: QR code not readable.")

# Save annotated result
output_dir = "outputs/integration_results"
os.makedirs(output_dir, exist_ok=True)

output_path = os.path.join(
    output_dir, "FP002_hybrid_result.jpg"
)

cv2.imwrite(output_path, output)

print("Result saved to:", output_path)
