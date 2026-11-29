from flask import Flask, render_template, request, send_from_directory
from ultralytics import YOLO
from werkzeug.utils import secure_filename

from pathlib import Path
from collections import Counter
from datetime import datetime
import csv
import uuid
import cv2

from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction


# =========================================================
# FLASK CONFIGURATION
# =========================================================

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent

UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
RESULT_FOLDER = BASE_DIR / "static" / "results"
REPORT_FOLDER = BASE_DIR / "static" / "reports"

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
RESULT_FOLDER.mkdir(parents=True, exist_ok=True)
REPORT_FOLDER.mkdir(parents=True, exist_ok=True)

app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}


# =========================================================
# LOAD YOLO MODEL
# =========================================================

MODEL_PATH = BASE_DIR / "models" / "best_merged.pt"

print("\nLoading YOLO model...")

model = YOLO(str(MODEL_PATH))

print("YOLO model loaded successfully!")


# =========================================================
# LOAD SAHI MODEL
# =========================================================

sahi_model = None


def load_sahi_model():
    global sahi_model

    if sahi_model is None:

        print("Loading SAHI model...")

        sahi_model = AutoDetectionModel.from_pretrained(
            model_type="ultralytics",
            model_path=str(MODEL_PATH),
            confidence_threshold=0.30,
            device="cpu"
        )

        print("SAHI model loaded successfully!")

    return sahi_model


# =========================================================
# CHECK IMAGE FILE
# =========================================================

def allowed_file(filename):

    if "." not in filename:
        return False

    extension = filename.rsplit(".", 1)[1].lower()

    return extension in ALLOWED_EXTENSIONS


# =========================================================
# HOTSPOT ANALYSIS
# =========================================================

def analyze_hotspots(image, detections):

    image_height, image_width = image.shape[:2]

    rows = 3
    columns = 3

    cell_width = image_width / columns
    cell_height = image_height / rows

    grid_counts = {}

    # Initialize all 9 regions
    for row in range(rows):

        for column in range(columns):

            region = f"R{row + 1}-C{column + 1}"

            grid_counts[region] = 0

    # Count detected objects in each region
    for detection in detections:

        center_x = detection["center_x"]
        center_y = detection["center_y"]

        column = int(center_x / cell_width)
        row = int(center_y / cell_height)

        column = min(max(column, 0), columns - 1)
        row = min(max(row, 0), rows - 1)

        region = f"R{row + 1}-C{column + 1}"

        grid_counts[region] += 1

    hotspot_data = []

    for row in range(rows):

        for column in range(columns):

            region = f"R{row + 1}-C{column + 1}"

            count = grid_counts[region]

            if count >= 4:
                level = "High"

            elif count >= 2:
                level = "Medium"

            else:
                level = "Low"

            hotspot_data.append({
                "region": region,
                "count": count,
                "level": level
            })

    high_hotspots = sum(
        1 for item in hotspot_data
        if item["level"] == "High"
    )

    medium_hotspots = sum(
        1 for item in hotspot_data
        if item["level"] == "Medium"
    )

    return hotspot_data, high_hotspots, medium_hotspots


# =========================================================
# DRAW HOTSPOT GRID
# =========================================================

def draw_hotspot_grid(image, detections):

    image_height, image_width = image.shape[:2]

    rows = 3
    columns = 3

    cell_width = image_width / columns
    cell_height = image_height / rows

    grid_counts = {}

    for row in range(rows):

        for column in range(columns):

            region = f"R{row + 1}-C{column + 1}"

            grid_counts[region] = 0

    # Count detections
    for detection in detections:

        center_x = detection["center_x"]
        center_y = detection["center_y"]

        column = min(
            max(int(center_x / cell_width), 0),
            columns - 1
        )

        row = min(
            max(int(center_y / cell_height), 0),
            rows - 1
        )

        region = f"R{row + 1}-C{column + 1}"

        grid_counts[region] += 1

    overlay = image.copy()

    for row in range(rows):

        for column in range(columns):

            region = f"R{row + 1}-C{column + 1}"

            count = grid_counts[region]

            x1 = int(column * cell_width)
            y1 = int(row * cell_height)

            x2 = int((column + 1) * cell_width)
            y2 = int((row + 1) * cell_height)

            # Determine hotspot color
            if count >= 4:

                color = (0, 0, 255)

            elif count >= 2:

                color = (0, 165, 255)

            else:

                color = (0, 200, 0)

            # Draw transparent hotspot region
            cv2.rectangle(
                overlay,
                (x1, y1),
                (x2, y2),
                color,
                -1
            )

            # Draw region boundary
            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                color,
                3
            )

            # Draw region label
            label = f"{region}: {count}"

            cv2.putText(
                image,
                label,
                (x1 + 8, y1 + 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

    # Blend overlay with original detection image
    image = cv2.addWeighted(
        overlay,
        0.15,
        image,
        0.85,
        0
    )

    return image


# =========================================================
# STANDARD YOLO DETECTION
# =========================================================

def standard_detection(image_path):

    predictions = model.predict(
        source=str(image_path),
        imgsz=640,
        conf=0.25,
        device="cpu",
        verbose=False
    )

    prediction = predictions[0]

    plotted_image = prediction.plot()

    detections = []

    category_counts = Counter()

    if prediction.boxes is not None:

        for box in prediction.boxes:

            class_id = int(box.cls[0].item())

            confidence = float(box.conf[0].item())

            class_name = model.names[class_id]

            coordinates = box.xyxy[0].tolist()

            x1, y1, x2, y2 = coordinates

            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2

            category_counts[class_name] += 1

            detections.append({
                "class_name": class_name,
                "confidence": round(confidence * 100, 2),
                "center_x": center_x,
                "center_y": center_y
            })

    return plotted_image, detections, category_counts


# =========================================================
# SAHI DETAILED DETECTION
# =========================================================

def detailed_detection(image_path):

    detection_model = load_sahi_model()

    result = get_sliced_prediction(
        str(image_path),
        detection_model,
        slice_height=256,
        slice_width=256,
        overlap_height_ratio=0.20,
        overlap_width_ratio=0.20,
        postprocess_type="NMS",
        postprocess_match_metric="IOU",
        postprocess_match_threshold=0.50,
        verbose=0
    )

    original_image = cv2.imread(str(image_path))

    if original_image is None:

        raise ValueError("Unable to read uploaded image.")

    detections = []

    category_counts = Counter()

    for object_prediction in result.object_prediction_list:

        category_name = object_prediction.category.name

        confidence = float(object_prediction.score.value)

        if confidence < 0.30:
            continue

        bbox = object_prediction.bbox.to_xyxy()

        x1, y1, x2, y2 = map(int, bbox)

        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        # Draw detection box
        cv2.rectangle(
            original_image,
            (x1, y1),
            (x2, y2),
            (50, 230, 150),
            2
        )

        label = f"{category_name} {confidence:.2f}"

        cv2.putText(
            original_image,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (50, 230, 150),
            2
        )

        category_counts[category_name] += 1

        detections.append({
            "class_name": category_name,
            "confidence": round(confidence * 100, 2),
            "center_x": center_x,
            "center_y": center_y
        })

    return original_image, detections, category_counts


# =========================================================
# CSV REPORT DOWNLOAD ROUTE
# =========================================================

@app.route("/download-report/<report_filename>")
def download_report(report_filename):

    safe_filename = secure_filename(report_filename)

    if not safe_filename or not safe_filename.lower().endswith(".csv"):

        return "Invalid report filename.", 400

    report_path = REPORT_FOLDER / safe_filename

    if not report_path.is_file():

        return "CSV report not found. Please run detection again.", 404

    return send_from_directory(
        str(REPORT_FOLDER),
        safe_filename,
        as_attachment=True,
        download_name=safe_filename
    )


# =========================================================
# HOME PAGE
# =========================================================

@app.route("/", methods=["GET", "POST"])
def index():

    result_data = None

    error_message = None

    if request.method == "POST":

        # Check uploaded file
        if "image" not in request.files:

            error_message = "Please select an image."

            return render_template(
                "index.html",
                result=result_data,
                error=error_message
            )

        file = request.files["image"]

        if file.filename == "":

            error_message = "No image selected."

            return render_template(
                "index.html",
                result=result_data,
                error=error_message
            )

        if not allowed_file(file.filename):

            error_message = (
                "Invalid image format. "
                "Upload JPG, JPEG, PNG or WEBP."
            )

            return render_template(
                "index.html",
                result=result_data,
                error=error_message
            )

        # Save uploaded image
        original_filename = secure_filename(file.filename)

        unique_id = uuid.uuid4().hex[:10]

        saved_filename = f"{unique_id}_{original_filename}"

        upload_path = UPLOAD_FOLDER / saved_filename

        file.save(str(upload_path))

        detection_mode = request.form.get(
            "detection_mode",
            "standard"
        )

        try:

            print("\nStarting plastic detection...")

            # Select detection mode
            if detection_mode == "detailed":

                plotted_image, detections, category_counts = (
                    detailed_detection(upload_path)
                )

                mode_name = "SAHI Detailed Detection"

            else:

                plotted_image, detections, category_counts = (
                    standard_detection(upload_path)
                )

                mode_name = "Standard YOLO Detection"

            # Load original image
            original_image = cv2.imread(str(upload_path))

            if original_image is None:

                raise ValueError("Unable to read uploaded image.")

            # Analyze hotspots
            (
                hotspot_data,
                high_hotspots,
                medium_hotspots
            ) = analyze_hotspots(
                original_image,
                detections
            )

            # Create hotspot lookup
            hotspot_lookup = {
                item["region"]: item
                for item in hotspot_data
            }

            # Assign region to each detection
            image_height, image_width = original_image.shape[:2]

            cell_width = image_width / 3
            cell_height = image_height / 3

            for detection in detections:

                column = min(
                    max(
                        int(detection["center_x"] / cell_width),
                        0
                    ),
                    2
                )

                row = min(
                    max(
                        int(detection["center_y"] / cell_height),
                        0
                    ),
                    2
                )

                region_name = f"R{row + 1}-C{column + 1}"

                detection["hotspot_region"] = region_name

                detection["hotspot_level"] = (
                    hotspot_lookup[region_name]["level"]
                )

            # Draw hotspot grid
            plotted_image = draw_hotspot_grid(
                plotted_image,
                detections
            )

            # Save result image
            result_filename = f"result_{unique_id}.jpg"

            result_path = RESULT_FOLDER / result_filename

            image_saved = cv2.imwrite(
                str(result_path),
                plotted_image
            )

            if not image_saved:

                raise ValueError("Unable to save detection image.")

            # =================================================
            # GENERATE CSV REPORT
            # =================================================

            report_filename = f"report_{unique_id}.csv"

            report_path = REPORT_FOLDER / report_filename

            report_columns = [
                "record_type",
                "image_name",
                "analysis_date",
                "detection_mode",
                "object_category",
                "confidence_percent",
                "hotspot_region",
                "hotspot_level",
                "region_object_count",
                "total_objects"
            ]

            analysis_date = datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            )

            with open(
                report_path,
                "w",
                newline="",
                encoding="utf-8-sig"
            ) as csv_file:

                writer = csv.DictWriter(
                    csv_file,
                    fieldnames=report_columns
                )

                writer.writeheader()

                # Write individual detection records
                for detection in detections:

                    region_info = hotspot_lookup[
                        detection["hotspot_region"]
                    ]

                    writer.writerow({
                        "record_type": "DETECTION",
                        "image_name": original_filename,
                        "analysis_date": analysis_date,
                        "detection_mode": mode_name,
                        "object_category": detection["class_name"],
                        "confidence_percent": detection["confidence"],
                        "hotspot_region": detection["hotspot_region"],
                        "hotspot_level": detection["hotspot_level"],
                        "region_object_count": region_info["count"],
                        "total_objects": len(detections)
                    })

                # Write all nine hotspot regions
                for hotspot in hotspot_data:

                    writer.writerow({
                        "record_type": "HOTSPOT_REGION",
                        "image_name": original_filename,
                        "analysis_date": analysis_date,
                        "detection_mode": mode_name,
                        "object_category": "",
                        "confidence_percent": "",
                        "hotspot_region": hotspot["region"],
                        "hotspot_level": hotspot["level"],
                        "region_object_count": hotspot["count"],
                        "total_objects": len(detections)
                    })

                # Write summary if no objects were detected
                if not detections:

                    writer.writerow({
                        "record_type": "SUMMARY",
                        "image_name": original_filename,
                        "analysis_date": analysis_date,
                        "detection_mode": mode_name,
                        "object_category": "No objects detected",
                        "confidence_percent": "",
                        "hotspot_region": "",
                        "hotspot_level": "",
                        "region_object_count": "",
                        "total_objects": 0
                    })

            # =================================================
            # SEND RESULTS TO HTML
            # =================================================

            result_data = {
                "original_image": f"uploads/{saved_filename}",
                "result_image": f"results/{result_filename}",
                "report_file": report_filename,
                "total_objects": len(detections),
                "category_counts": dict(category_counts),
                "detections": detections,
                "hotspot_data": hotspot_data,
                "high_hotspots": high_hotspots,
                "medium_hotspots": medium_hotspots,
                "image_name": original_filename,
                "date": datetime.now().strftime(
                    "%d-%m-%Y %H:%M:%S"
                ),
                "mode": mode_name
            }

            print("Detection completed successfully!")
            print("CSV report created:", report_filename)

        except Exception as error:

            print("\nDETECTION ERROR:")
            print(error)

            error_message = (
                "Detection failed. "
                "Please check the VS Code terminal."
            )

    return render_template(
        "index.html",
        result=result_data,
        error=error_message
    )


# =========================================================
# RUN FLASK APPLICATION
# =========================================================

if __name__ == "__main__":

    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000
    )