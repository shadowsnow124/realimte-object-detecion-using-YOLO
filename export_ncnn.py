"""Convert a YOLO .pt model to NCNN for the Raspberry Pi. Run this once on a PC.

Install the tools first:  pip install -r requirements-export.txt
"""
import argparse
import os
import shutil
import sys
import tempfile

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(
        description="Convert a YOLO model to NCNN", formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--model", default="models/yolov8n.pt", help="YOLO .pt file")
    parser.add_argument("--imgsz", type=int, default=640, help="input size, a multiple of 32")
    args = parser.parse_args()

    if not os.path.isfile(args.model):
        sys.exit(f"Error: Model file '{args.model}' not found.")
    if args.imgsz <= 0 or args.imgsz % 32:
        sys.exit("Error: --imgsz must be a multiple of 32, for example 320, 416 or 640.")

    output = f"{os.path.splitext(args.model)[0]}_{args.imgsz}_ncnn_model"
    if os.path.exists(output):
        sys.exit(f"Error: '{output}' already exists. Delete it first to export again.")

    # Export in a temporary folder so the extra files it creates do not end up in models/
    with tempfile.TemporaryDirectory() as folder:
        model_copy = shutil.copy(args.model, folder)
        exported = YOLO(model_copy).export(format="ncnn", imgsz=args.imgsz)
        shutil.move(exported, output)
    print(f"\nDone. Copy the folder '{output}' to the Raspberry Pi.")


if __name__ == "__main__":
    main()
