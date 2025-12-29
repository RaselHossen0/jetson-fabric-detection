#!/usr/bin/env python3
import os
import sys
from pathlib import Path

# Add parent directory to path to import inference_engine
_script_dir = os.path.dirname(os.path.abspath(__file__))
_parent_dir = os.path.dirname(_script_dir)
# Also add current working directory as fallback
_cwd = os.getcwd()

# Add both paths if not already present
for path in [_parent_dir, _cwd]:
    if path not in sys.path:
        sys.path.insert(0, path)

import cv2

# Check if inference_engine.py exists
_inference_engine_path = os.path.join(_parent_dir, 'inference_engine.py')
if not os.path.exists(_inference_engine_path):
    print(f"Error: inference_engine.py not found in {_parent_dir}")
    sys.exit(1)

try:
from inference_engine import YOLOv8TensorRTInference  # uses your TensorRT engine + postprocessing
except ImportError as e:
    error_msg = str(e)
    if 'tensorrt' in error_msg.lower() or 'pycuda' in error_msg.lower():
        print(f"Error: Missing required dependencies: {error_msg}")
        print(f"Please install TensorRT and PyCUDA on Jetson")
    else:
        print(f"Error importing inference_engine.py: {error_msg}")
    sys.exit(1)


def main():
    engine_path = "models/best_model_20251118_154646.engine"  # change if needed
    input_dir = Path("detected_frames")
    output_dir = Path("detected_frames_trt")
    output_dir.mkdir(exist_ok=True)

    exts = {".jpg", ".jpeg", ".png", ".bmp"}

    print("======================================")
    print(" TensorRT Inference on detected_frames")
    print("======================================")
    print(f"Engine      : {engine_path}")
    print(f"Input dir   : {input_dir.resolve()}")
    print(f"Output dir  : {output_dir.resolve()}")
    print("======================================")

    inferencer = YOLOv8TensorRTInference(engine_path, conf_threshold=0.3)

    image_files = sorted(
        [p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in exts]
    )

    if not image_files:
        print("No images found in detected_frames/.")
        return

    print(f"Found {len(image_files)} images")

    for i, img_path in enumerate(image_files, 1):
        print(f"[{i}/{len(image_files)}] {img_path.name}", end="", flush=True)
        try:
            original, detections = inferencer.infer(str(img_path))
            annotated = inferencer.draw_detections(original, detections)
            out_path = output_dir / img_path.name
            cv2.imwrite(str(out_path), annotated)
            print(f" -> {len(detections)} detections, saved to {out_path.name}")
        except Exception as e:
            print(f" -> ERROR: {e}")

    print("Done.")


if __name__ == "__main__":
    main()
