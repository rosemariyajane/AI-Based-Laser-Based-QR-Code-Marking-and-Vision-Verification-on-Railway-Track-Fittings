
import cv2
import os

# Load fishplate image
image_path = "fishplate_qr_jpg_only/Clean_QR/FP002_clean.jpg"
image = cv2.imread(image_path)

if image is None:
    print("Error: Image not found!")
    exit()

# Initialize OpenCV QR detector
detector = cv2.QRCodeDetector()

# Detect and decode QR
data, points, _ = detector.detectAndDecode(image)

if points is not None:
    print("QR code detected!")

    points = points[0].astype(int)

    print("QR coordinates:")
    print(points)

    # Draw a tight polygon around the QR code
    cv2.polylines(
        image,
        [points],
        True,
        (0, 255, 0),
        3
    )

    if data:
        print("Decoded content:", data)
        print("RESULT: ACCEPT")
    else:
        print("QR detected but not decoded.")
        print("RESULT: REJECT")

else:
    print("No QR code detected.")
    print("RESULT: REJECT")

# Save result
os.makedirs("outputs/opencv_detection", exist_ok=True)

cv2.imwrite(
    "outputs/opencv_detection/FP002_opencv_result.jpg",
    image
)

print("Result image saved!")
