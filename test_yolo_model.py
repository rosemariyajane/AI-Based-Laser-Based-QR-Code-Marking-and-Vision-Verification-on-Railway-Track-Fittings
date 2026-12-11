
from ultralytics import YOLO

# Load the trained YOLO model
model = YOLO("models/best.pt")

print("YOLO model loaded successfully!")

# Display model information
model.info()
