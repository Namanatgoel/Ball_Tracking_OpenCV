# Volleyball Computer Vision Pipeline

## Overview
This repository contains a classical and deep-learning hybrid computer vision pipeline to detect and track a volleyball, track players, and maintain a real-time count of players on each side of the court. The project iterates through multiple tracking methodologies to handle occlusion, noise, and temporal instability.

## Technical Methodologies

The repository includes multiple developmental iterations, evaluating different detection and tracking algorithms.

### 1. HSV Color Masking + SORT (`CV.ipynb`)
* **Detection:** OpenCV color space masking (Yellow/Blue bounds) with morphological operations (`cv2.MORPH_OPEN`/`CLOSE`) for the ball. YOLOv8n for players.
* **Tracking:** Basic Kalman Filter for the ball; simple custom SORT-like IOU tracker for players.
* **Drawback:** Brittle. Color masking fails under varying lighting and motion blur.

### 2. Pure YOLOv8 Detection (`CV_YOLO_only.ipynb`)
* **Detection:** YOLOv8n (Class 0: Person, Class 32: Sports Ball).
* **Filtering:** Manual bounding box area constraints ($50 < \\text{Area} < 0.01 \\times \\text{Frame Area}$) to reject false positives.
* **Drawback:** High frequency of missed ball detections due to low confidence on small, fast-moving objects.

### 3. YOLOv8 + Mean Rolling Buffer (`CV_mean_approach.ipynb`)
* **Detection:** YOLOv8n.
* **Tracking (Ball):** Time-series coordinate stabilization using a 15-frame rolling deque to calculate a moving average.
* **Drawback:** Introduces visual lag; the tracked trajectory trails the actual ball position.

### 4. Final Stabilized Pipeline (`CV_new_2.ipynb`)
* **Detection:** YOLOv8n running on CUDA.
* **Masking:** Static polygon masking via `cv2.fillPoly` to isolate the court boundaries and reject background noise.
* **Player Tracking:** Custom IOU-based matching algorithm with a 20-frame max-miss tolerance to maintain ID persistence during occlusions.
* **Ball Tracking:** Kalman Filter (4 state variables, 2 measurements). Handles short gaps in YOLO detection (up to 5 frames) by predicting the trajectory before dropping the track.
* **Team Classification:** Spatial division utilizing a horizontal coordinate threshold (`SPLIT_Y = 350`).
* **Temporal Stabilization:** Counter leverages a 30-frame rolling history, outputting the statistical mode (`Counter.most_common`) to eliminate UI flickering during momentary misclassifications.

## Prerequisites

* Ubuntu / Linux environment
* CUDA Toolkit & cuDNN
* Python 3.10+

## Installation & Setup
```
1. Clone the repository via SSH:
Code output
File generated.

bash
git clone git@github.com:Namanatgoel/YOUR_REPO_NAME.git
cd YOUR_REPO_NAME

2. Initialize standard dependencies:

Bash
pip install opencv-python numpy ultralytics torch torchvision

3. Configure .gitignore to prevent pushing large media files or model weights that exceed GitHub's 50MB/100MB limits:

Plaintext
# .gitignore
*.mp4
*.avi
*.pt
__pycache__/
.ipynb_checkpoints/

## Execution
Execute the stabilized pipeline. Verify your local path variables (VIDEO_PATH, OUTPUT_PATH) match your directory structure before running.

Bash
jupyter nbconvert --to script CV_new_2.ipynb
python CV_new_2.py```
