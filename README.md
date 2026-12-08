# Object Detector (V1)

A lightweight, modular Python object detection web application built with **Ultralytics YOLO** and **Gradio**, optimized for CPU-only inference on Windows laptops (8 GB RAM).

## Features

- **Single Everyday-Object Model (`models/yolo_objects.pt`)**: Configured for common real-world objects (`person`, `bus`, `car`, `motorcycle`, `bicycle`, `truck`, `pen`, `bottle`, `glasses`, `laptop`, `monitor`, `keyboard`, `mouse`, `bag`, `backpack`, `cell phone`, `book`, `cup`, `watch`, `headphones`, `chair`, `table`, `umbrella`, `clock`, `camera`).
- **Custom Model Support**: Drop any `.pt` weights into `models/` and click **Refresh** in the UI to switch models.
- **Real-Time Threshold Controls**: Adjust **Confidence** (default `0.40`) and **IoU** (default `0.45`) sliders.
- **Three Input Modes**:
  - **Image**: Upload or paste an image, inspect bounding boxes + detections table, and download the annotated PNG.
  - **Video**: Upload an `.mp4` video with configurable **Frame Skip** for fast CPU processing and download the annotated MP4.
  - **Live Webcam**: Auto-starting browser webcam stream with bounding boxes, live FPS overlay, and clean hardware camera shutdown via **Stop Camera**.
- **Alert & CSV Logging**: Enter comma-separated classes in **Alert Classes** to trigger a visual warning banner when matched, and download all logged detections from `outputs/detections_log.csv`.

## Project Structure

```text
Object_Detector/
├── app.py              # Gradio UI, event handlers, alerts, and CSV logging
├── detector.py         # YOLODetector wrapper (CPU inference, video frame-skipping, cleanup)
├── models/             # YOLO weights (yolo_objects.pt by default; drop custom .pt files here)
├── outputs/            # Saved annotated images/videos and detections_log.csv
├── requirements.txt    # Python dependencies
└── README.md
```

## Quick Start

1. **Create and activate a virtual environment** (Windows PowerShell):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies** (CPU-only PyTorch recommended for 8 GB laptops):
   ```powershell
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   ```

3. **Run the application**:
   ```powershell
   python app.py
   ```
   Open **http://127.0.0.1:7860** in your browser.
