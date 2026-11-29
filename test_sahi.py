from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
from PIL import Image
import numpy as np
import cv2
import os

# Load your trained YOLO model
detection_model = AutoDetectionModel.from_pretrained(
    model_type="ultralytics",
    model_path="models/best_merged.pt",
    confidence_threshold=0.30,
    device="cpu"
)

# Enter the path of your river image
image_path = "river_test.webp"

# Check whether image exists
if not os.path.exists(image_path):
    print("Image not found:", image_path)
    print("Place your river image in the project folder.")
    exit()

# Load image
image = Image.open(image_path).convert("RGB")

# Convert image to NumPy array
image_array = np.array(image)

print("Image loaded successfully")
print("Image size:", image.size)

# Run sliced prediction
result = get_sliced_prediction(
    image_array,
    detection_model,
    slice_height=256,
    slice_width=256,
    overlap_height_ratio=0.20,
    overlap_width_ratio=0.20,
    verbose=1
)

# Get detections
predictions = result.object_prediction_list

print("\nTotal detections:", len(predictions))

# Print detected objects
for prediction in predictions:

    class_name = prediction.category.name
    confidence = prediction.score.value

    print(
        f"Detected: {class_name} | "
        f"Confidence: {confidence:.2f}"
    )


# Save annotated image
output_dir = "sahi_output"

os.makedirs(output_dir, exist_ok=True)

result.export_visuals(
    export_dir=output_dir,
    file_name="sahi_result.jpg"
)

print("\nResult saved inside:", output_dir)