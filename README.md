# Hierarchical Computer Vision for Tracking Macro-Plastic Accumulation Hotspots Along River Networks

## Project Overview

River plastic pollution is a major environmental problem. Plastic waste carried by rivers can accumulate along riverbanks and eventually reach the ocean.

This project uses computer vision and deep learning to detect macro-plastic waste in river and riverbank images and identify regions with higher concentrations of detected plastic objects.

The system provides an interactive web application where users can upload river images, detect plastic waste, visualize accumulation hotspots, and download detection reports.

## Objectives

- Detect macro-plastic waste in river and riverbank images.
- Identify different plastic waste categories.
- Estimate the concentration of detected objects in different image regions.
- Visualize plastic accumulation hotspots.
- Provide downloadable detection results for further analysis.

## Technologies Used

- Python
- YOLO26
- SAHI (Slicing Aided Hyper Inference)
- OpenCV
- Flask
- HTML
- CSS
- CSV

## Plastic Categories

The model detects the following five categories:

1. Can
2. Plastic Bag
3. Plastic Bottle
4. Plastic Box
5. Plastic Cup

## System Features

### 1. Standard Plastic Detection

Uses the trained YOLO model to detect plastic waste in uploaded images.

### 2. Detailed Detection Using SAHI

Uses sliced image inference to improve the detection of smaller plastic objects in high-resolution images.

### 3. Plastic Category Identification

Identifies the detected plastic category and displays the model's confidence score.

### 4. Hotspot Analysis

Divides the uploaded image into a 3 × 3 grid containing nine regions.

The system counts the detected plastic objects in each region and classifies the regions as:

- Low: 0–1 detected objects
- Medium: 2–3 detected objects
- High: 4 or more detected objects

### 5. Hotspot Visualization

Displays the detected objects and hotspot grid on the processed image.

Color representation:

- Green: Low
- Orange: Medium
- Red: High

### 6. CSV Detection Report

Generates a downloadable CSV report containing:

- Image name
- Analysis date
- Detection mode
- Plastic category
- Confidence percentage
- Hotspot region
- Hotspot level
- Number of objects in each region
- Total detected objects

## Dataset

The project uses the Riverine Plastic Litter Dataset and a small supplementary dataset exported from Roboflow.

The original dataset contains images and annotations for five plastic waste categories.

The supplementary dataset was merged with the original dataset to provide additional training examples.

### Dataset Split

| Dataset | Number of Images |
|---|---:|
| Training | 990 |
| Validation | 248 |
| Testing | 125 |
| Total | 1,363 |

The dataset is divided into training, validation, and testing subsets.

## Model Evaluation

The merged model was evaluated on the merged test dataset.

| Metric | Result |
|---|---:|
| Precision | 95.6% |
| Recall | 86.8% |
| mAP@50 | 90.2% |
| mAP@50–95 | 53.6% |

These results represent evaluation on the project's test dataset. Real-world performance may vary depending on image quality, lighting, object size, background, and environmental conditions.

## Project Structure

```text
river-plastic-hotspot-detection/
│
├── app.py
├── README.md
├── requirements.txt
│
├── models/
│   └── best_merged.pt
│
├── dataset/
│   ├── raw/
│   ├── merged_river/
│   └── roboflow_export/
│
├── templates/
│   └── index.html
│
├── static/
│   ├── uploads/
│   ├── results/
│   └── reports/
│
├── convert_dataset.py
├── prepare_merged_dataset.py
└── test_sahi.py
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/river-plastic-hotspot-detection.git
```

### 2. Navigate to the Project Folder

```bash
cd river-plastic-hotspot-detection
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
python app.py
```

### 7. Open the Website

Open the following address in your browser:

```text
http://127.0.0.1:5000
```

## How to Use

1. Open the web application.
2. Upload a river or riverbank image.
3. Select Standard Detection or Detailed Detection (SAHI).
4. Click Detect Plastic.
5. View the detected plastic objects.
6. Review the hotspot region analysis.
7. Download the detection image.
8. Download the CSV detection report.

## Hotspot Methodology

The hotspot analysis is based on the spatial distribution of detected objects within the uploaded image.

The image is divided into nine equal regions. Each detected object's center point determines the region to which it belongs.

Regions with more detected objects are assigned higher hotspot levels.

This method provides a relative image-based estimate of plastic accumulation. It does not calculate actual geographic coordinates or confirm environmental pollution levels in the field.

## Applications

- River pollution monitoring
- Plastic waste identification
- Environmental image analysis
- Preliminary cleanup planning
- Computer vision research
- Environmental awareness and education

## Limitations

- Detection performance depends on the quality of the input image.
- Small, occluded, or partially visible objects may be missed.
- False detections may occur in complex backgrounds.
- Hotspot levels are based on object counts within image regions.
- The system does not currently use GPS coordinates or geospatial river mapping.
- Dataset evaluation results may not represent performance in all real-world river environments.

## Future Improvements

- Collect more diverse river and riverbank images.
- Improve detection of small and partially hidden plastic objects.
- Integrate GPS-based river location information.
- Support comparison of hotspot results across multiple images.
- Develop a larger environmental monitoring dataset.

## Author

Varun Bellad

Artificial Intelligence and Machine Learning

## Project Purpose

This project demonstrates how computer vision and deep learning can support the identification and preliminary analysis of macro-plastic waste in river environments.
## Project Screenshots

### Homepage
![Homepage](screenshots/homepage.png)

### Standard Plastic Detection
![Standard Detection](screenshots/standard_detection.png)

### Detailed Detection Using SAHI
![SAHI Detection](screenshots/sahi_detection.png)

### Hotspot Analysis
![Hotspot Analysis](screenshots/hotspot_analysis.png)

### CSV Detection Report
![CSV Report](screenshots/csv_report.png)