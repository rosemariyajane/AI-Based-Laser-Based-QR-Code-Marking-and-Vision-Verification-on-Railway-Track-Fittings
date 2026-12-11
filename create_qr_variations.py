
import cv2
import numpy as np
import os

# Input image
image_path = "outputs/qr_marked/fishplate_10_perspective_large.png"

# Output folder
output_folder = "outputs/qr_variations/fishplate_10"
os.makedirs(output_folder, exist_ok=True)

image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError("Input image not found.")

# Detect QR code
detector = cv2.QRCodeDetector()
data, points, _ = detector.detectAndDecode(image)

if points is None:
    raise Exception("QR code could not be detected.")

# Find QR region
points = points[0].astype(int)
x, y, w, h = cv2.boundingRect(points)

pad = 8
x1 = max(0, x - pad)
y1 = max(0, y - pad)
x2 = min(image.shape[1], x + w + pad)
y2 = min(image.shape[0], y + h + pad)

# Extract QR region
qr_region = image[y1:y2, x1:x2].copy()

# 1. BLURRED QR
blurred_image = image.copy()
blurred_image[y1:y2, x1:x2] = cv2.GaussianBlur(
    qr_region, (31, 31), 0
)

# 2. SCRATCHED QR
scratched_image = image.copy()
scratch_region = scratched_image[y1:y2, x1:x2]

rh, rw = scratch_region.shape[:2]

cv2.line(scratch_region, (rw//4, rh//3),
         (3*rw//4, rh//2), (120, 120, 120), 5)

cv2.line(scratch_region, (rw//3, 3*rh//4),
         (2*rw//3, rh//4), (150, 150, 150), 4)

scratched_image[y1:y2, x1:x2] = scratch_region

# 3. PARTIALLY DAMAGED QR
damaged_image = image.copy()
damage_region = damaged_image[y1:y2, x1:x2]

cv2.rectangle(
    damage_region,
    (rw//2, rh//2),
    (rw-1, rh-1),
    (100, 100, 100),
    -1
)

damaged_image[y1:y2, x1:x2] = damage_region

# 4. FADED QR
faded_image = image.copy()

faded_region = cv2.addWeighted(
    qr_region, 0.35,
    np.full_like(qr_region, 255), 0.65,
    0
)

faded_image[y1:y2, x1:x2] = faded_region

# Save all variations
variations = {
    "blurred": blurred_image,
    "scratched": scratched_image,
    "damaged": damaged_image,
    "faded": faded_image
}

for name, output in variations.items():
    output_path = os.path.join(
        output_folder,
        f"fishplate_10_{name}.png"
    )
    cv2.imwrite(output_path, output)
    print("Saved:", output_path)

print("\nAll four QR variations generated successfully!")
