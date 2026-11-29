from pathlib import Path
import xml.etree.ElementTree as ET
import random
import shutil
import yaml

# Dataset source folders
BASE = Path("dataset/raw/Riverine Plastic Litter Dataset/5 categories")

ANNOTATIONS = BASE / "Annotations"
PHOTO = BASE / "photo"
TEST = BASE / "test"

# Output folders
IMAGE_OUTPUT = Path("dataset/images")
LABEL_OUTPUT = Path("dataset/labels")

# Plastic categories
CLASSES = [
    "can",
    "plastic bag",
    "plastic bottle",
    "plastic box",
    "plastic cup"
]

CLASS_MAP = {name: i for i, name in enumerate(CLASSES)}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def find_images(folder):
    result = {}

    for file in folder.rglob("*"):
        if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS:
            result[file.stem.lower()] = file

    return result


def convert_xml_to_yolo(image_path, xml_path, label_path):
    root = ET.parse(xml_path).getroot()

    size = root.find("size")

    if size is not None:
        image_width = int(size.findtext("width"))
        image_height = int(size.findtext("height"))
    else:
        from PIL import Image

        with Image.open(image_path) as image:
            image_width, image_height = image.size

    labels = []

    for obj in root.findall("object"):
        class_name = obj.findtext("name")

        if class_name not in CLASS_MAP:
            continue

        bbox = obj.find("bndbox")

        xmin = float(bbox.findtext("xmin"))
        ymin = float(bbox.findtext("ymin"))
        xmax = float(bbox.findtext("xmax"))
        ymax = float(bbox.findtext("ymax"))

        x_center = ((xmin + xmax) / 2) / image_width
        y_center = ((ymin + ymax) / 2) / image_height

        width = (xmax - xmin) / image_width
        height = (ymax - ymin) / image_height

        class_id = CLASS_MAP[class_name]

        labels.append(
            f"{class_id} {x_center:.6f} {y_center:.6f} "
            f"{width:.6f} {height:.6f}"
        )

    label_path.parent.mkdir(parents=True, exist_ok=True)

    label_path.write_text(
        "\n".join(labels),
        encoding="utf-8"
    )


print("Searching for images...")

photo_images = find_images(PHOTO)
test_images = find_images(TEST)

all_images = {**photo_images, **test_images}

xml_files = [
    file for file in ANNOTATIONS.rglob("*")
    if file.is_file() and file.suffix.lower() == ".xml"
]

print("Photo images:", len(photo_images))
print("Test images:", len(test_images))
print("XML annotations:", len(xml_files))

# Match image files with XML files
photo_pairs = []
test_pairs = []

for xml_file in xml_files:
    image = all_images.get(xml_file.stem.lower())

    if image is None:
        continue

    pair = (image, xml_file)

    if PHOTO in image.parents:
        photo_pairs.append(pair)
    elif TEST in image.parents:
        test_pairs.append(pair)

print("Matched photo pairs:", len(photo_pairs))
print("Matched test pairs:", len(test_pairs))

if not photo_pairs and not test_pairs:
    raise RuntimeError("No matching images and annotations found!")

# Split photo images into train and validation
random.seed(42)
random.shuffle(photo_pairs)

split_index = int(len(photo_pairs) * 0.8)

train_pairs = photo_pairs[:split_index]
val_pairs = photo_pairs[split_index:]

print("Training images:", len(train_pairs))
print("Validation images:", len(val_pairs))
print("Test images:", len(test_pairs))


# Remove previous generated folders
for split in ["train", "val", "test"]:
    image_folder = IMAGE_OUTPUT / split
    label_folder = LABEL_OUTPUT / split

    if image_folder.exists():
        shutil.rmtree(image_folder)

    if label_folder.exists():
        shutil.rmtree(label_folder)


def process_pairs(pairs, split):
    print("Processing", split, "...")

    for image_path, xml_path in pairs:
        destination_image = IMAGE_OUTPUT / split / image_path.name
        destination_label = LABEL_OUTPUT / split / (image_path.stem + ".txt")

        destination_image.parent.mkdir(parents=True, exist_ok=True)

        shutil.copy2(image_path, destination_image)

        convert_xml_to_yolo(
            image_path,
            xml_path,
            destination_label
        )


process_pairs(train_pairs, "train")
process_pairs(val_pairs, "val")
process_pairs(test_pairs, "test")


# Create data.yaml
data_config = {
    "path": str(Path("dataset").resolve()),
    "train": "images/train",
    "val": "images/val",
    "test": "images/test",
    "names": {
        index: name
        for index, name in enumerate(CLASSES)
    }
}

with open("data.yaml", "w", encoding="utf-8") as file:
    yaml.safe_dump(data_config, file, sort_keys=False)

print("Conversion completed!")
print("YOLO dataset and data.yaml created successfully.")