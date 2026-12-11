
import cv2
import os

# Main project directory
PROJECT_FOLDER = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

# Bolt and nut dataset directory
DATASET_FOLDER = os.path.join(PROJECT_FOLDER, "bolt_nut")

categories = [
    "Clean_QR",
    "Blurred_QR",
    "Scratched_QR",
    "Faded_QR",
    "Damaged_QR"
]

extensions = (".jpg", ".jpeg", ".png")

detector = cv2.QRCodeDetector()

total = 0
readable = 0
unreadable = 0
detected_not_decoded = 0

print("\n===== BOLT AND NUT QR READABILITY TEST =====")

for category in categories:

    print(f"\n--- {category} ---")

    folder = os.path.join(DATASET_FOLDER, category)

    if not os.path.isdir(folder):
        print("FOLDER NOT FOUND")
        continue

    for filename in sorted(os.listdir(folder)):

        if not filename.lower().endswith(extensions):
            continue

        image_path = os.path.join(folder, filename)
        image = cv2.imread(image_path)

        if image is None:
            print(filename, "- IMAGE ERROR")
            continue

        total += 1
        data = ""
        points = None

        # Try original and enlarged images
        for scale in [1, 1.5, 2, 3]:

            if scale == 1:
                test_image = image
            else:
                test_image = cv2.resize(
                    image,
                    None,
                    fx=scale,
                    fy=scale,
                    interpolation=cv2.INTER_CUBIC
                )

            data, points, _ = detector.detectAndDecode(test_image)

            if data:
                break

        if data:
            readable += 1
            print(f"{filename} - ACCEPT | {data}")

        elif points is not None:
            detected_not_decoded += 1
            unreadable += 1
            print(f"{filename} - DETECTED BUT NOT DECODED")

        else:
            unreadable += 1
            print(f"{filename} - REJECT")


print("\n===== FINAL SUMMARY =====")
print("Total images:", total)
print("Readable:", readable)
print("Unreadable:", unreadable)
print("Detected but not decoded:", detected_not_decoded)

if total > 0:
    rate = (readable / total) * 100
    print("Readability rate:", round(rate, 2), "%")
else:
    print("No images found. Check the bolt_nut folder.")

print("\n===== TEST COMPLETED =====")
