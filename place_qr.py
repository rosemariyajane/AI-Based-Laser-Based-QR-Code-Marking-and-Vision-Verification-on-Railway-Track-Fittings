
import cv2
import os
import numpy as np

# Input image and QR code
image_path = "railway_images/fishplates/10.png"
qr_path = "outputs/generated_qr/QR_3.png"

# Load images
image = cv2.imread(image_path)
qr = cv2.imread(qr_path, cv2.IMREAD_GRAYSCALE)

if image is None or qr is None:
    raise FileNotFoundError("Image or QR code not found. Check file paths.")

height, width = image.shape[:2]

# Create preview
scale = min(1000 / width, 700 / height, 1)

preview = cv2.resize(
    image,
    (int(width * scale), int(height * scale))
)

# Make QR code larger
size = 500

qr = cv2.resize(
    qr,
    (size, size),
    interpolation=cv2.INTER_NEAREST
)

points = []

def click_corners(event, x, y, flags, param):

    if event == cv2.EVENT_LBUTTONDOWN:

        original_x = int(x / scale)
        original_y = int(y / scale)

        points.append([original_x, original_y])

        print(f"Corner {len(points)} selected.")

        if len(points) == 4:

            src = np.float32([
                [0, 0],
                [size - 1, 0],
                [size - 1, size - 1],
                [0, size - 1]
            ])

            dst = np.float32(points)

            matrix = cv2.getPerspectiveTransform(src, dst)

            warped = cv2.warpPerspective(
                qr, matrix, (width, height)
            )

            mask = cv2.warpPerspective(
                np.ones((size, size), dtype=np.uint8) * 255,
                matrix,
                (width, height)
            )

            dark = image.astype(np.float32) * 0.30
            light = image.astype(np.float32) * 0.80 + 45

            result = np.where(
                warped[:, :, None] < 128,
                dark,
                light
            )

            result = np.clip(
                result, 0, 255
            ).astype(np.uint8)

            blended = cv2.addWeighted(
                result, 0.85, image, 0.15, 0
            )

            output = image.copy()
            output[mask > 0] = blended[mask > 0]

            output_folder = "outputs/qr_marked"
            os.makedirs(output_folder, exist_ok=True)

            output_path = os.path.join(
                output_folder,
                "fishplate_10_perspective_large.png"
            )

            cv2.imwrite(output_path, output)

            print("\nQR marking completed!")
            print("Saved:", output_path)

            cv2.destroyAllWindows()


window_name = "Select 4 QR corners - clockwise"

cv2.namedWindow(window_name)
cv2.setMouseCallback(window_name, click_corners)

print("Click FOUR corners in this order:")
print("1. Top-left")
print("2. Top-right")
print("3. Bottom-right")
print("4. Bottom-left")

cv2.imshow(window_name, preview)
cv2.waitKey(0)
cv2.destroyAllWindows()
