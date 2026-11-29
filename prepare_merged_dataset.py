from pathlib import Path
import shutil

# -------------------------------------------------
# PATHS
# -------------------------------------------------

project_dir = Path(__file__).resolve().parent

original_dataset = project_dir / "dataset"
roboflow_dataset = original_dataset / "roboflow_export"
merged_dataset = original_dataset / "merged_river"

# -------------------------------------------------
# CLASS ID MAPPING
# -------------------------------------------------

# Original classes:
# 0 = can
# 1 = plastic bag
# 2 = plastic bottle
# 3 = plastic box
# 4 = plastic cup

# Roboflow classes:
# 0 = can
# 1 = plastic bag
# 2 = plastic bottle
# 3 = plastic cup

class_mapping = {
    0: 0,
    1: 1,
    2: 2,
    3: 4
}

image_extensions = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp"
}

# -------------------------------------------------
# CREATE DESTINATION FOLDERS
# -------------------------------------------------

for split in ["train", "val", "test"]:
    (merged_dataset / "images" / split).mkdir(
        parents=True,
        exist_ok=True
    )

    (merged_dataset / "labels" / split).mkdir(
        parents=True,
        exist_ok=True
    )

# -------------------------------------------------
# COPY ORIGINAL DATASET
# -------------------------------------------------

print("\nCopying original dataset...")

for split in ["train", "val", "test"]:

    original_images = original_dataset / "images" / split
    original_labels = original_dataset / "labels" / split

    destination_images = merged_dataset / "images" / split
    destination_labels = merged_dataset / "labels" / split

    if not original_images.exists():
        raise FileNotFoundError(
            f"Original image folder not found: {original_images}"
        )

    if not original_labels.exists():
        raise FileNotFoundError(
            f"Original label folder not found: {original_labels}"
        )

    images = [
        file for file in original_images.iterdir()
        if file.is_file()
        and file.suffix.lower() in image_extensions
    ]

    for image in images:

        label = original_labels / f"{image.stem}.txt"

        if not label.exists():
            raise FileNotFoundError(
                f"Missing original label: {label}"
            )

        shutil.copy2(
            image,
            destination_images / image.name
        )

        shutil.copy2(
            label,
            destination_labels / label.name
        )

    print(f"Original {split}: {len(images)} images copied")

# -------------------------------------------------
# COPY ROBOFLOW DATASET
# -------------------------------------------------

print("\nAdding Roboflow images...")

roboflow_splits = {
    "train": "train",
    "valid": "val",
    "test": "test"
}

for roboflow_split, destination_split in roboflow_splits.items():

    source_images = (
        roboflow_dataset
        / roboflow_split
        / "images"
    )

    source_labels = (
        roboflow_dataset
        / roboflow_split
        / "labels"
    )

    destination_images = (
        merged_dataset
        / "images"
        / destination_split
    )

    destination_labels = (
        merged_dataset
        / "labels"
        / destination_split
    )

    if not source_images.exists():
        raise FileNotFoundError(
            f"Roboflow image folder not found: {source_images}"
        )

    if not source_labels.exists():
        raise FileNotFoundError(
            f"Roboflow label folder not found: {source_labels}"
        )

    images = [
        file for file in source_images.iterdir()
        if file.is_file()
        and file.suffix.lower() in image_extensions
    ]

    for image in images:

        source_label = source_labels / f"{image.stem}.txt"

        if not source_label.exists():
            raise FileNotFoundError(
                f"Missing Roboflow label: {source_label}"
            )

        # Avoid filename conflicts
        new_image_name = image.name

        if (destination_images / new_image_name).exists():

            new_image_name = f"roboflow_{image.name}"

        new_image_path = destination_images / new_image_name

        new_label_path = (
            destination_labels
            / f"{Path(new_image_name).stem}.txt"
        )

        # Copy image
        shutil.copy2(
            image,
            new_image_path
        )

        # Convert Roboflow class IDs
        converted_lines = []

        with open(source_label, "r") as file:

            for line in file:

                parts = line.strip().split()

                if not parts:
                    continue

                old_class_id = int(parts[0])

                if old_class_id not in class_mapping:
                    raise ValueError(
                        f"Unexpected class ID {old_class_id} "
                        f"in {source_label}"
                    )

                new_class_id = class_mapping[old_class_id]

                parts[0] = str(new_class_id)

                converted_lines.append(
                    " ".join(parts)
                )

        # Save converted annotation
        with open(new_label_path, "w") as file:

            file.write(
                "\n".join(converted_lines)
            )

            if converted_lines:
                file.write("\n")

    print(
        f"Roboflow {roboflow_split}: "
        f"{len(images)} images added to {destination_split}"
    )

# -------------------------------------------------
# CREATE DATA YAML
# -------------------------------------------------

yaml_path = merged_dataset / "data.yaml"

dataset_path = merged_dataset.resolve().as_posix()

yaml_content = f"""path: {dataset_path}
train: images/train
val: images/val
test: images/test

names:
  0: can
  1: plastic bag
  2: plastic bottle
  3: plastic box
  4: plastic cup
"""

with open(yaml_path, "w") as file:
    file.write(yaml_content)

print("\nCombined dataset created successfully!")
print(f"Dataset YAML: {yaml_path}")

# -------------------------------------------------
# FINAL IMAGE COUNTS
# -------------------------------------------------

print("\nFinal dataset counts:")

for split in ["train", "val", "test"]:

    image_folder = merged_dataset / "images" / split

    count = len([
        file for file in image_folder.iterdir()
        if file.is_file()
        and file.suffix.lower() in image_extensions
    ])

    print(f"{split}: {count} images")