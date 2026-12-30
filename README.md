# Real-Time Object Detection using YOLO11n

This project uses [Ultralytics YOLOv11n](https://github.com/ultralytics/ultralytics) with OpenCV to run **real-time object detection** from your webcam.  
It allows you to:
- Select YOLO models interactively from a `models/` folder.
- Adjust confidence threshold.
- Change video resolution.
- Display FPS (frames per second) on screen.

---

## Requirements
- Python **3.8+**
- Webcam (480p)

## How to install
1. Create a virtual environment:
```bash
python -m venv venv
```
2. Activate it.

Windows:
```bash
venv\Scripts\activate
```
Linux:
```bash
source venv/bin/activate
```
3. Install the requirements:
```bash
pip install -r requirements.txt
```

## How to run
```bash
python main.py
```
Choose a model, confidence and resolution, or press Enter to use the defaults.
Press `q` in the video window to quit.
