from pathlib import Path
import shutil

source = Path("datasets")
destination = source / "yolo_dataset"

splits = ["train", "valid", "test"]

for split in splits:

    # Copy images
    source_images = source / split / "images"
    destination_images = destination / split / "images"

    # Copy cleaned labels
    source_labels = source / split / "labels_clean"
    destination_labels = destination / split / "labels"

    destination_images.mkdir(parents=True, exist_ok=True)
    destination_labels.mkdir(parents=True, exist_ok=True)

    for file in source_images.iterdir():
        if file.is_file():
            shutil.copy2(file, destination_images / file.name)

    for file in source_labels.glob("*.txt"):
        shutil.copy2(file, destination_labels / file.name)

    print(f"{split.upper()} dataset copied successfully!")

print("\nDataset preparation completed!")