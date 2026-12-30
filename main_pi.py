"""Real-time object detection for the Raspberry Pi 4 with a USB camera and a screen.

Three things run side by side so the video stays smooth while YOLO is busy:
  - Camera thread:   always keeps only the newest frame
  - Detector thread: runs YOLO (NCNN) on the newest frame at its own speed
  - Main thread:     shows the video with the latest boxes

Create the NCNN model first, on a PC, with export_ncnn.py.
"""
import argparse
import os
import sys
import threading
import time

import cv2
import ncnn
import numpy as np
import yaml

DEFAULT_MODEL_DIR = "models/yolov8n_640_ncnn_model"
DEFAULT_CONFIDENCE = 0.55
NMS_IOU = 0.7  # Overlap above which two boxes count as the same object
WINDOW_NAME = "YOLO Raspberry Pi 4"
CAMERA_TIMEOUT = 5  # Seconds without a new frame before giving up


class FpsCounter:
    """FPS averaged over recent frames, so the number does not jump around."""

    def __init__(self):
        self.fps = 0.0
        self._last = None

    def tick(self):
        now = time.perf_counter()
        if self._last is not None:
            fps = 1 / max(now - self._last, 1e-6)
            self.fps = 0.9 * self.fps + 0.1 * fps if self.fps else fps
        self._last = now


class Camera:
    """Reads the camera in a thread and keeps only the newest frame."""

    def __init__(self, index, width, height):
        self._cap = cv2.VideoCapture(index)
        if not self._cap.isOpened():
            raise RuntimeError(f"Could not open camera {index}.")
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._new_frame = threading.Condition()
        self._frame = None
        self._frame_id = 0
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while self._running:
            success, frame = self._cap.read()
            with self._new_frame:
                if success:
                    self._frame = frame
                    self._frame_id += 1
                else:
                    self._running = False
                self._new_frame.notify_all()
        self._cap.release()

    def wait_for_frame(self, last_id, timeout):
        """Return (frame, id) once there is a frame newer than last_id, else (None, last_id)."""
        with self._new_frame:
            self._new_frame.wait_for(lambda: self._frame_id > last_id or not self._running, timeout)
            if self._frame_id > last_id:
                return self._frame, self._frame_id
            return None, last_id

    @property
    def running(self):
        return self._running

    def stop(self):
        self._running = False
        self._thread.join(timeout=2)


class YoloNcnn:
    """Runs a YOLO detection model exported to NCNN."""

    def __init__(self, model_dir, confidence, threads):
        with open(os.path.join(model_dir, "metadata.yaml"), encoding="utf-8") as f:
            metadata = yaml.safe_load(f)
        self.names = metadata["names"]
        self.input_height, self.input_width = metadata["imgsz"]
        self._confidence = confidence
        self._net = ncnn.Net()
        self._net.opt.num_threads = threads
        for load, name in ((self._net.load_param, "model.ncnn.param"), (self._net.load_model, "model.ncnn.bin")):
            path = os.path.join(model_dir, name)
            if load(path) != 0:
                raise RuntimeError(f"Could not load '{path}'.")

    def detect(self, frame):
        """Return a list of (x1, y1, x2, y2, confidence, class_id) in frame pixels."""
        # Fit the frame into the model input without stretching it, and pad the rest with grey
        height, width = frame.shape[:2]
        scale = min(self.input_width / width, self.input_height / height)
        new_width, new_height = round(width * scale), round(height * scale)
        left = (self.input_width - new_width) // 2
        top = (self.input_height - new_height) // 2
        image = np.full((self.input_height, self.input_width, 3), 114, dtype=np.uint8)
        resized = frame if scale == 1 else cv2.resize(frame, (new_width, new_height))
        image[top:top + new_height, left:left + new_width] = resized

        # OpenCV gives BGR pixels from 0-255; YOLO expects RGB from 0-1
        blob = ncnn.Mat.from_pixels(
            image, ncnn.Mat.PixelType.PIXEL_BGR2RGB, self.input_width, self.input_height
        )
        blob.substract_mean_normalize([], [1 / 255] * 3)  # "substract" is NCNN's own spelling

        extractor = self._net.create_extractor()
        extractor.input("in0", blob)
        status, output = extractor.extract("out0")
        if status != 0:
            raise RuntimeError("NCNN could not run the model.")

        # One column per candidate box: centre x, centre y, width, height, then a score per class
        output = np.array(output)
        class_ids = output[4:].argmax(axis=0)
        scores = output[4:].max(axis=0)
        keep = scores > self._confidence
        if not keep.any():
            return []
        boxes, scores, class_ids = output[:4, keep].T, scores[keep], class_ids[keep]
        boxes[:, :2] -= boxes[:, 2:] / 2  # Centre to top-left corner

        # Keep only the best box where several overlap on the same object
        best = cv2.dnn.NMSBoxesBatched(
            boxes.tolist(), scores.tolist(), class_ids.tolist(), self._confidence, NMS_IOU
        )
        detections = []
        for i in best:
            x, y, w, h = boxes[i]
            x1, x2 = np.clip([(x - left) / scale, (x + w - left) / scale], 0, width)
            y1, y2 = np.clip([(y - top) / scale, (y + h - top) / scale], 0, height)
            detections.append((int(x1), int(y1), int(x2), int(y2), float(scores[i]), int(class_ids[i])))
        return detections


class Detector:
    """Runs YOLO in a thread on the newest camera frame."""

    def __init__(self, camera, model):
        self.detections = []
        self.fps = FpsCounter()
        self.error = None
        self._camera = camera
        self._model = model
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        frame_id = 0
        try:
            while self._running and self._camera.running:
                frame, frame_id = self._camera.wait_for_frame(frame_id, timeout=0.5)
                if frame is not None:
                    self.detections = self._model.detect(frame)
                    self.fps.tick()
        except Exception as e:  # Passed on to the main thread, which stops the app
            self.error = e

    def stop(self):
        self._running = False
        self._thread.join(timeout=5)


def draw(frame, detections, names, video_fps, detection_fps):
    """Return a copy of the frame with the boxes, labels and FPS drawn on it."""
    frame = frame.copy()  # The detector may still be reading the original
    for x1, y1, x2, y2, confidence, class_id in detections:
        label = f"{names[class_id]} {confidence:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        (label_width, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        bottom = max(y1, 18)  # Keep the label visible when the box touches the top edge
        cv2.rectangle(frame, (x1, bottom - 18), (x1 + label_width + 6, bottom), (0, 255, 0), cv2.FILLED)
        cv2.putText(frame, label, (x1 + 3, bottom - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    text = f"Video: {video_fps:.0f} FPS  Detection: {detection_fps:.1f} FPS"
    cv2.putText(frame, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
    return frame


def show_video(camera, detector, names):
    """Show the video until 'q' is pressed."""
    video_fps = FpsCounter()
    frame_id = 0
    last_frame_time = time.monotonic()
    while True:
        frame, frame_id = camera.wait_for_frame(frame_id, timeout=0.1)
        if detector.error:
            raise RuntimeError(f"Detection stopped: {detector.error}")
        if frame is not None:
            last_frame_time = time.monotonic()
            video_fps.tick()
            cv2.imshow(WINDOW_NAME, draw(frame, detector.detections, names, video_fps.fps, detector.fps.fps))
        elif not camera.running or time.monotonic() - last_frame_time > CAMERA_TIMEOUT:
            raise RuntimeError("The camera stopped sending frames.")
        if cv2.waitKey(1) & 0xFF == ord("q"):
            return


def confidence_value(text):
    value = float(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError("must be between 0.0 and 1.0")
    return value


def parse_args():
    parser = argparse.ArgumentParser(
        description="YOLO object detection for the Raspberry Pi 4",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", default=DEFAULT_MODEL_DIR, help="NCNN model folder made by export_ncnn.py")
    parser.add_argument("--conf", type=confidence_value, default=DEFAULT_CONFIDENCE, help="minimum confidence, 0.0-1.0")
    parser.add_argument("--camera", type=int, default=0, help="camera number")
    parser.add_argument("--width", type=int, default=640, help="camera width")
    parser.add_argument("--height", type=int, default=480, help="camera height")
    parser.add_argument("--threads", type=int, default=4, help="CPU cores used for detection")
    return parser.parse_args()


def main():
    args = parse_args()
    if not os.path.isdir(args.model):
        sys.exit(f"Error: Model folder '{args.model}' not found. Create it on a PC with export_ncnn.py.")

    camera = detector = None
    try:
        model = YoloNcnn(args.model, args.conf, args.threads)
        camera = Camera(args.camera, args.width, args.height)
        print(f"Model input: {model.input_width}x{model.input_height}. Press 'q' in the video window to quit.")
        detector = Detector(camera, model)
        show_video(camera, detector, model.names)
    except KeyboardInterrupt:
        pass
    except (RuntimeError, OSError) as e:
        sys.exit(f"Error: {e}")
    finally:
        if detector:
            detector.stop()
        if camera:
            camera.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
