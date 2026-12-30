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

## Raspberry Pi 4
`main_pi.py` is a version for the Raspberry Pi 4 with a USB camera and a screen.
It runs YOLOv8n at 640x640 with NCNN, so the Pi does not need PyTorch. The video
stays smooth while the boxes update at a slower speed, expected to be about 3 times
a second.

You need the 64-bit Raspberry Pi OS. A heatsink or fan is recommended.

**1. On your PC**, inside the virtual environment, convert the model (once):
```bash
pip install -r requirements-export.txt
```
```bash
python export_ncnn.py
```
This creates the folder `models/yolov8n_640_ncnn_model`.

**2. On the Raspberry Pi**, get this project and copy that folder into its `models/`
folder. Then install and run:
```bash
python3 -m venv venv
```
```bash
source venv/bin/activate
```
```bash
pip install -r requirements-pi.txt
```
```bash
python main_pi.py
```
Press `q` in the video window to quit.

| Option | Use |
|---|---|
| `--conf 0.35` | Find more distant objects, with more false detections (default 0.55) |
| `--camera 1` | Use another camera |
| `--threads 3` | Try this if the video is not smooth (default 4) |

**If 640 is too slow**, run `python export_ncnn.py --imgsz 416` on your PC, copy the new
folder to the Pi, and run `python main_pi.py --model models/yolov8n_416_ncnn_model`.
