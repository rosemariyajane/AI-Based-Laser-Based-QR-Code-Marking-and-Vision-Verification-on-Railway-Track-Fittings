
import qrcode
import os

# Folder to save generated QR codes
output_folder = "outputs/generated_qr"
os.makedirs(output_folder, exist_ok=True)

# Sample railway component information
components = [
    "Rail Clip - RC001",
    "Rail Clip - RC002",
    "Fish Plate - FP001",
    "Fish Plate - FP002",
    "Bolt and Nut - BN001",
    "Bolt and Nut - BN002"
]

# Generate QR codes
for i, data in enumerate(components, start=1):
    qr = qrcode.make(data)
    file_path = os.path.join(output_folder, f"QR_{i}.png")
    qr.save(file_path)
    print(f"Generated: {file_path}")

print("All QR codes generated successfully!")
