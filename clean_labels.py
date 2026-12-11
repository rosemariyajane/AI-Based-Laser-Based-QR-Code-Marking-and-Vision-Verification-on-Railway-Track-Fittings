
from pathlib import Path

splits = ["train", "valid", "test"]
IOU_THRESHOLD = 0.90


def calculate_iou(box1, box2):
    x1 = max(box1[0] - box1[2] / 2, box2[0] - box2[2] / 2)
    y1 = max(box1[1] - box1[3] / 2, box2[1] - box2[3] / 2)

    x2 = min(box1[0] + box1[2] / 2, box2[0] + box2[2] / 2)
    y2 = min(box1[1] + box1[3] / 2, box2[1] + box2[3] / 2)

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = box1[2] * box1[3]
    area2 = box2[2] * box2[3]

    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0


for split in splits:

    label_folder = Path("datasets") / split / "labels"
    output_folder = Path("datasets") / split / "labels_clean"

    output_folder.mkdir(parents=True, exist_ok=True)

    total_qr = 0
    removed_duplicates = 0
    removed_other_class = 0

    for label_file in label_folder.glob("*.txt"):

        cleaned_boxes = []

        for line in label_file.read_text().splitlines():

            if not line.strip():
                continue

            values = line.split()
            class_id = int(values[0])

            if class_id == 0:
                removed_other_class += 1
                continue

            if class_id != 1 or len(values) != 5:
                raise ValueError(f"Invalid annotation: {label_file}")

            box = list(map(float, values[1:]))
            total_qr += 1

            duplicate = any(
                calculate_iou(box, existing) > IOU_THRESHOLD
                for existing in cleaned_boxes
            )

            if duplicate:
                removed_duplicates += 1
            else:
                cleaned_boxes.append(box)

        output_file = output_folder / label_file.name

        output_file.write_text(
            "".join(
                "0 " + " ".join(map(str, box)) + "\n"
                for box in cleaned_boxes
            )
        )

    print(f"\n{split.upper()}")
    print("QR boxes found:", total_qr)
    print("Other-class boxes removed:", removed_other_class)
    print("Duplicate boxes removed:", removed_duplicates)

print("\nCleaning completed!")
