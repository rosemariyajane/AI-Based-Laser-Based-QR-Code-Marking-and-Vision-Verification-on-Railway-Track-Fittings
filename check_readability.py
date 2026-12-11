
import cv2

image_path = "outputs/qr_marked/fishplate_10_perspective_large.png"

image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError("Image not found.")

detector = cv2.QRCodeDetector()

data, points, _ = detector.detectAndDecode(image)

if not data:
    enlarged = cv2.resize(
        image, None,
        fx=3, fy=3,
        interpolation=cv2.INTER_CUBIC
    )
    data, points, _ = detector.detectAndDecode(enlarged)

if data:
    print("RESULT: ACCEPT")
    print("QR code is READABLE")
    print("Decoded information:", data)
else:
    print("RESULT: REJECT")
    print("QR code is UNREADABLE")
