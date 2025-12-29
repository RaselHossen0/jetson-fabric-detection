#!/usr/bin/env python3
"""
RTSP inference (no drawing)
 - Connects to RTSP using the same stable logic as rtsp_inference.py
 - Runs TensorRT inference and stores raw detections per frame to JSONL
 - Optional: save raw frames that contain detections (no overlays)
"""

import argparse
import contextlib
import json
import logging
import os
import sys
import time
from datetime import datetime

import cv2
import numpy as np

# Reduce noisy FFmpeg logs
os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "-8"


@contextlib.contextmanager
def suppress_stderr():
    """Context manager to suppress stderr output"""
    with open(os.devnull, "w") as devnull:
        old_stderr = sys.stderr
        sys.stderr = devnull
        try:
            yield
        finally:
            sys.stderr = old_stderr


# Add parent dir to path for inference_engine import
_script_dir = os.path.dirname(os.path.abspath(__file__))
_parent_dir = os.path.dirname(_script_dir)
_cwd = os.getcwd()
for path in [_parent_dir, _cwd]:
    if path not in sys.path:
        sys.path.insert(0, path)

# Import inference engine
from inference_engine import YOLOv8TensorRTInference, CLASS_NAMES  # noqa: E402


def setup_error_logging(log_file="camera_errors.log"):
    """Setup error logging to file"""
    log_dir = os.path.dirname(log_file) if os.path.dirname(log_file) else "."
    if log_dir and not os.path.exists(log_dir):
        os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger("camera_errors")
    logger.setLevel(logging.ERROR)
    logger.handlers = []

    file_handler = logging.FileHandler(log_file, mode="a")
    file_handler.setLevel(logging.ERROR)
    file_formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    file_handler.setFormatter(file_formatter)
    logger.addHandler(file_handler)
    return logger


def connect_rtsp(rtsp_url: str):
    """RTSP connection logic aligned with rtsp_inference.py"""
    backends = []
    if hasattr(cv2, "CAP_FFMPEG"):
        backends.append(cv2.CAP_FFMPEG)
    if hasattr(cv2, "CAP_GSTREAMER"):
        backends.append(cv2.CAP_GSTREAMER)

    rtsp_options = "?rtsp_transport=tcp&timeout=5000000"
    rtsp_url_with_options = rtsp_url + rtsp_options

    cap = None
    for backend in backends:
        try:
            print(f"  Trying backend {backend}...")
            cap = cv2.VideoCapture(rtsp_url_with_options, backend)
            if not cap.isOpened():
                cap = cv2.VideoCapture(rtsp_url, backend)

            if cap.isOpened():
                try:
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                except Exception:
                    pass
                print(f"✅ Connected using backend: {backend}")
                break
            else:
                if cap:
                    cap.release()
                cap = None
        except Exception as e:  # pragma: no cover - best effort
            if cap:
                try:
                    cap.release()
                except Exception:
                    pass
            cap = None
            print(f"  Backend {backend} failed: {e}")

    if cap is None or not cap.isOpened():
        print("  Trying default backend with RTSP options...")
        cap = cv2.VideoCapture(rtsp_url_with_options)
        if not cap.isOpened():
            cap = cv2.VideoCapture(rtsp_url)

    if cap and cap.isOpened():
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
    return cap if cap and cap.isOpened() else None


def ensure_dir(path: str):
    if path and not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def process_rtsp_stream_nodraw(
    rtsp_url: str,
    engine_path: str,
    conf_threshold: float = 0.3,
    output_jsonl: str = "detections.jsonl",
    save_frames: bool = False,
    frames_dir: str = "frames_raw",
    skip_frames: int = 1,
):
    """
    Run RTSP inference without drawing.

    - Writes one JSON line per processed frame with detections (empty list if none).
    - Optionally saves the raw frame (no overlays) when detections exist.
    """
    error_logger = setup_error_logging("camera_errors.log")
    ensure_dir(os.path.dirname(output_jsonl) or ".")
    if save_frames:
        ensure_dir(frames_dir)

    print("=" * 60)
    print("RTSP Inference (no drawing)")
    print("=" * 60)
    print(f"RTSP URL: {rtsp_url}")
    print(f"Model: {engine_path}")
    print(f"Confidence threshold: {conf_threshold}")
    print(f"Skip frames: {skip_frames}")
    print(f"JSONL output: {output_jsonl}")
    if save_frames:
        print(f"Raw frames with detections will be saved to: {frames_dir}/")
    print("=" * 60)

    # Load engine
    try:
        print("Loading inference engine...")
        inferencer = YOLOv8TensorRTInference(engine_path, conf_threshold)
        print("✅ Inference engine loaded!")
    except Exception as e:
        print(f"❌ Error loading inference engine: {e}")
        return False

    # Connect RTSP
    print("\nConnecting to RTSP stream...")
    cap = connect_rtsp(rtsp_url)
    if cap is None:
        print("❌ Error: Could not open RTSP stream")
        return False

    # Verify frames can be read
    print("Verifying stream by reading a test frame...")
    test_ok = False
    for i in range(10):
        ret, test_frame = cap.read()
        if ret and test_frame is not None:
            test_ok = True
            print(f"✅ Read test frame (attempt {i+1})")
            break
        time.sleep(0.2)
    if not test_ok:
        print("❌ Could not read frames from stream")
        cap.release()
        return False

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or test_frame.shape[1]
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or test_frame.shape[0]
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Stream resolution: {width}x{height}, FPS: {fps}")

    frame_idx = 0
    processed = 0
    detections_written = 0
    start_time = time.time()

    with open(output_jsonl, "a", encoding="utf-8") as f_jsonl:
        try:
            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    print("⚠️  Frame read failed, retrying...")
                    time.sleep(0.01)
                    continue

                frame_idx += 1
                if skip_frames > 1 and (frame_idx % skip_frames) != 0:
                    continue

                processed += 1
                ts = time.time()

                try:
                    dets = inferencer.infer_frame(frame)
                except Exception as e:
                    error_logger.error(f"Inference error on frame {frame_idx}: {e}")
                    dets = []

                # Save detections to JSONL
                record = {
                    "frame_index": frame_idx,
                    "timestamp": ts,
                    "datetime": datetime.fromtimestamp(ts).isoformat(),
                    "width": width,
                    "height": height,
                    "detections": [],
                }
                for det in dets:
                    x1, y1, x2, y2, conf, class_id = det
                    record["detections"].append(
                        {
                            "bbox": [float(x1), float(y1), float(x2), float(y2)],
                            "conf": float(conf),
                            "class_id": int(class_id),
                            "class_name": CLASS_NAMES[int(class_id)]
                            if int(class_id) < len(CLASS_NAMES)
                            else f"Class{int(class_id)}",
                        }
                    )

                f_jsonl.write(json.dumps(record) + "\n")
                detections_written += 1

                # Optionally save raw frame if detections exist
                if save_frames and record["detections"]:
                    filename = os.path.join(
                        frames_dir,
                        f"frame_{frame_idx:06d}_{int(ts)}_{len(record['detections'])}det.jpg",
                    )
                    cv2.imwrite(filename, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])

                if processed % 50 == 0:
                    elapsed = time.time() - start_time
                    fps_proc = processed / elapsed if elapsed > 0 else 0
                    print(
                        f"[{processed} frames] avg FPS: {fps_proc:.2f} | last dets: {len(record['detections'])}"
                    )

        except KeyboardInterrupt:
            print("\nInterrupted by user")
        finally:
            try:
                cap.release()
            except Exception:
                pass

            # Cleanup inference engine to avoid CUDA context issues
            try:
                import pycuda.driver as cuda  # noqa: F401

                current_context = cuda.Context.get_current()
                if current_context is not None:
                    try:
                        cuda.Context.pop()
                    except Exception:
                        pass
            except Exception:
                pass

    elapsed = time.time() - start_time
    fps_proc = processed / elapsed if elapsed > 0 else 0
    print("\n" + "=" * 60)
    print("RTSP inference (no draw) finished")
    print("=" * 60)
    print(f"Frames processed: {processed}")
    print(f"JSONL lines written: {detections_written}")
    print(f"Output JSONL: {output_jsonl}")
    if save_frames:
        print(f"Raw frames (detections only) saved to: {frames_dir}/")
    print(f"Avg processing FPS: {fps_proc:.2f}")
    print("=" * 60)
    return True


def main():
    parser = argparse.ArgumentParser(
        description="RTSP inference without drawing (saves detections to JSONL)"
    )
    parser.add_argument("--rtsp", type=str, required=True, help="RTSP URL")
    parser.add_argument("--engine", type=str, required=True, help="TensorRT engine path")
    parser.add_argument("--conf", type=float, default=0.3, help="Confidence threshold")
    parser.add_argument(
        "--output",
        type=str,
        default="detections.jsonl",
        help="Output JSONL file (one line per frame)",
    )
    parser.add_argument(
        "--save-frames",
        action="store_true",
        help="Save raw frames (only when detections exist)",
    )
    parser.add_argument(
        "--frames-dir",
        type=str,
        default="frames_raw",
        help="Directory to store raw frames (if --save-frames)",
    )
    parser.add_argument(
        "--skip",
        type=int,
        default=1,
        help="Process every Nth frame (1 = all frames)",
    )

    args = parser.parse_args()

    ok = process_rtsp_stream_nodraw(
        rtsp_url=args.rtsp,
        engine_path=args.engine,
        conf_threshold=args.conf,
        output_jsonl=args.output,
        save_frames=args.save_frames,
        frames_dir=args.frames_dir,
        skip_frames=args.skip,
    )
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()




