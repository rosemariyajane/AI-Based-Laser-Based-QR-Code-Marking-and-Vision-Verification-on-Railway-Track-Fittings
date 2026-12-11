
import cv2
import os

image_path = "outputs/qr_marked/fishplate_2_perspective.png"

image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError("Image not found.")

# Detect the QR code in the original image
detector = cv2.QRCodeDetector()
data, points, _ = detector.detectAndDecode(image)

if points is None:
    raise Exception("QR code could not be located.")

# Find the QR code boundaries
points = points[0].astype(int)

x, y, w, h = cv2.boundingRect(points)

# Add a small margin
pad = 8
x1 = max(0, x - pad)
y1 = max(0, y - pad)
x2 = min(image.shape[1], x + w + pad)
y2 = min(image.shape[0], y + h + pad)

# Blur only the QR code region
qr_region = image[y1:y2, x1:x2]
blurred_qr = cv2.GaussianBlur(qr_region, (31, 31), 0)

image[y1:y2, x1:x2] = blurred_qr

# Save separately
os.makedirs("outputs/qr_marked", exist_ok=True)

output_path = "outputs/qr_marked/fishplate_2_blurred.png"
cv2.imwrite(output_path, image)

print("QR-only blur created successfully!")
print("Saved at:", output_path)
