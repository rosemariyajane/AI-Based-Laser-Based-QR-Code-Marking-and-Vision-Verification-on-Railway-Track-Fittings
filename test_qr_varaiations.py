
import cv2
import os

folder = "outputs/qr_variations/fishplate_10"

files = [
    "fishplate_10_blurred.png",
    "fishplate_10_scratched.png",
    "fishplate_10_damaged.png",
    "fishplate_10_faded.png"
]

detector = cv2.QRCodeDetector()

for filename in files:
    path = os.path.join(folder, filename)
    image = cv2.imread(path)

    if image is None:
        print(filename, "- IMAGE NOT FOUND")
        continue

    data, points, _ = detector.detectAndDecode(image)

    if data:
        print(filename, "- ACCEPT")
        print("Decoded:", data)
    else:
        print(filename, "- REJECT")

    print("-" * 40)
