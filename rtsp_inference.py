#!/usr/bin/env python3
"""
Real-time Fabric Defect Detection on RTSP Stream
Runs YOLOv8 inference on Seeed Studio camera RTSP stream
"""

import cv2
import argparse
import sys
import time
import numpy as np
import os
import warnings
import contextlib
import logging
from datetime import datetime

# Suppress H.264 warnings (they're non-fatal)
os.environ['OPENCV_FFMPEG_LOGLEVEL'] = '-8'  # Suppress FFmpeg warnings
warnings.filterwarnings('ignore')

# Redirect stderr to suppress FFmpeg/H.264 warnings
@contextlib.contextmanager
def suppress_stderr():
    """Context manager to suppress stderr output"""
    with open(os.devnull, 'w') as devnull:
        old_stderr = sys.stderr
        sys.stderr = devnull
        try:
            yield
        finally:
            sys.stderr = old_stderr

# Check if display is available
def has_display():
    """Check if display is available and actually accessible"""
    # Check DISPLAY environment variable
    if 'DISPLAY' not in os.environ or not os.environ['DISPLAY']:
        return False
    
    # Try xdpyinfo first (safer - doesn't create windows)
    try:
        import subprocess
        result = subprocess.run(['xdpyinfo'], 
                              stdout=subprocess.DEVNULL, 
                              stderr=subprocess.DEVNULL, 
                              timeout=1)
        if result.returncode == 0:
            # Also try xset as additional check
            try:
                result2 = subprocess.run(['xset', 'q'], 
                                      stdout=subprocess.DEVNULL, 
                                      stderr=subprocess.DEVNULL, 
                                      timeout=1)
                return result2.returncode == 0
            except:
                return True  # xdpyinfo worked, so display is available
    except:
        pass
    
    return False

# Add parent directory to path to import inference_engine
_script_dir = os.path.dirname(os.path.abspath(__file__))
_parent_dir = os.path.dirname(_script_dir)
# Also add current working directory as fallback
_cwd = os.getcwd()

# Add both paths if not already present
for path in [_parent_dir, _cwd]:
    if path not in sys.path:
        sys.path.insert(0, path)

# Check if inference_engine.py exists
_inference_engine_path = os.path.join(_parent_dir, 'inference_engine.py')
if not os.path.exists(_inference_engine_path):
    print(f"Error: inference_engine.py not found")
    print(f"  Searched in: {_parent_dir}")
    print(f"  Current working directory: {_cwd}")
    sys.exit(1)

# Import inference engine
try:
    from inference_engine import YOLOv8TensorRTInference, CLASS_NAMES
except ImportError as e:
    error_msg = str(e)
    if 'tensorrt' in error_msg.lower() or 'pycuda' in error_msg.lower():
        print(f"Error: Missing required dependencies")
        print(f"  {error_msg}")
        print(f"\nPlease install TensorRT and PyCUDA on Jetson:")
        print(f"  TensorRT should be pre-installed on Jetson")
        print(f"  Try: pip3 install nvidia-tensorrt")
        print(f"  Or check if TensorRT is in your Python path")
    else:
        print(f"Error importing inference_engine.py:")
        print(f"  {error_msg}")
        print(f"  File location: {_inference_engine_path}")
    sys.exit(1)


def setup_error_logging(log_file="camera_errors.log"):
    """Setup error logging to file"""
    log_dir = os.path.dirname(log_file) if os.path.dirname(log_file) else "."
    if log_dir and not os.path.exists(log_dir):
        os.makedirs(log_dir, exist_ok=True)
    
    # Create logger
    logger = logging.getLogger('camera_errors')
    logger.setLevel(logging.ERROR)
    
    # Remove existing handlers to avoid duplicates
    logger.handlers = []
    
    # File handler
    file_handler = logging.FileHandler(log_file, mode='a')
    file_handler.setLevel(logging.ERROR)
    file_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(file_formatter)
    logger.addHandler(file_handler)
    
    return logger


def check_camera_connectivity(rtsp_url):
    """Quick check if camera is reachable"""
    import re
    import socket
    
    # Extract IP from RTSP URL
    match = re.search(r'@([\d.]+):', rtsp_url)
    if match:
        ip = match.group(1)
        try:
            # Try to connect to RTSP port (554)
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(2)
            result = sock.connect_ex((ip, 554))
            sock.close()
            return result == 0
        except:
            return False
    return True  # Can't check, assume OK



def process_rtsp_stream(rtsp_url, engine_path, conf_threshold=0.5,
                        show_stream=None, save_detections=False,
                        output_folder="detected_frames", skip_frames=1):
    """
    Process RTSP stream with fabric defect detection using GStreamer (Jetson GPU)
    """
    import logging, time, os, cv2, numpy as np
    from inference_engine import YOLOv8TensorRTInference, CLASS_NAMES

    # Setup error logging
    error_logger = setup_error_logging("camera_errors.log")

    # Auto-detect display if not specified
    if show_stream is None:
        show_stream = has_display()

    # Prepare output folder
    if save_detections:
        os.makedirs(output_folder, exist_ok=True)
        print(f"📁 Detected frames will be saved to: {output_folder}/")

    print("="*60)
    print("Real-time Fabric Defect Detection - RTSP Stream (GStreamer GPU)")
    print(f"RTSP URL: {rtsp_url}")
    print(f"Model: {engine_path}")
    print(f"Confidence threshold: {conf_threshold}")
    print(f"Display mode: {'✅ Enabled' if show_stream else 'Headless'}")
    print(f"Frame skipping: every {skip_frames} frame(s)")
    print("="*60)

    # Initialize inference engine
    try:
        print("\nLoading inference engine...")
        inferencer = YOLOv8TensorRTInference(engine_path, conf_threshold)
        print("✅ Inference engine loaded!")
    except Exception as e:
        print(f"❌ Error loading inference engine: {e}")
        return False

    # Construct Jetson-compatible GStreamer pipeline
    gst_pipeline = (
        f'rtspsrc location="{rtsp_url}" protocols=tcp latency=100 buffer-mode=auto '
        f'timeout=5000000 drop-on-latency=true ! '
        f'queue max-size-buffers=2 leaky=downstream ! '
        f'rtph264depay ! h264parse ! omxh264dec ! '
        f'nvvidconv ! video/x-raw,format=BGRx ! '
        f'videoconvert ! video/x-raw,format=BGR ! '
        f'appsink drop=true max-buffers=2'
    )
    
    print(f"Attempting GStreamer connection...")
    print(f"Pipeline: {gst_pipeline}")
    cap = cv2.VideoCapture(gst_pipeline, cv2.CAP_GSTREAMER)

    if not cap.isOpened():
        error_msg = f"Could not open RTSP stream via GStreamer: {rtsp_url}"
        print(f"❌ {error_msg}")
        error_logger.error(error_msg)
        return False
    print("✅ GStreamer pipeline created")

    # Try to read frames with timeout (non-blocking check)
    print("Testing frame capture (max 10 attempts)...")
    test_frame = None
    for attempt in range(10):
        ret, test_frame = cap.read()
        if ret and test_frame is not None:
            print(f"✅ Frame captured on attempt {attempt + 1}")
            break
        print(f"  Attempt {attempt + 1}/10...")
        time.sleep(0.5)
    
    if test_frame is None:
        error_msg = "Failed to read frames from RTSP stream after 10 attempts."
        print(f"❌ {error_msg}")
        error_logger.error(error_msg)
        cap.release()
        return False

    # Get stream properties
    height, width = test_frame.shape[:2]
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Stream resolution: {width}x{height}, FPS: {fps}")

    # Create display window if needed
    window_name = None
    if show_stream:
        window_name = 'Fabric Defect Detection - RTSP Stream'
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        max_width = 1920
        scale = min(1.0, max_width / width)
        cv2.resizeWindow(window_name, int(width*scale), int(height*scale))

    # Initialize counters
    frame_count = 0
    detection_count = 0
    inference_times = []
    start_time = time.time()
    frame_skip_counter = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                continue  # Skip if frame not ready

            frame_skip_counter += 1
            if frame_skip_counter < skip_frames:
                continue
            frame_skip_counter = 0
            frame_count += 1

            # Run inference
            inf_start = time.time()
            try:
                detections = inferencer.infer_frame(frame)
            except Exception as e:
                error_logger.error(f"Inference error frame {frame_count}: {e}")
                detections = []
            inf_time = (time.time() - inf_start) * 1000
            inference_times.append(inf_time)

            # Draw detections
            annotated_frame = frame.copy()
            if detections:
                detection_count += 1
                annotated_frame = inferencer.draw_detections(frame, detections)

                # Save frames if requested
                if save_detections:
                    ts = time.strftime("%Y%m%d_%H%M%S")
                    filename = f"{output_folder}/detection_{ts}_frame{frame_count:06d}_{len(detections)}defects.jpg"
                    cv2.imwrite(filename, annotated_frame)
                    if detection_count % 10 == 1 or detection_count <= 5:
                        print(f"💾 Saved: {filename}")

            # Add overlay info
            elapsed = time.time() - start_time
            avg_fps = frame_count / elapsed if elapsed > 0 else 0
            info_text = f"Frames: {frame_count} | Detections: {detection_count} | FPS: {avg_fps:.1f}"
            cv2.putText(annotated_frame, info_text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

            # Display frame
            if show_stream and window_name:
                cv2.imshow(window_name, annotated_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("Stream stopped by user")
                    break
                elif key == ord('s'):
                    fname = f"frame_{int(time.time())}.jpg"
                    cv2.imwrite(fname, annotated_frame)
                    print(f"✅ Frame saved: {fname}")

    except KeyboardInterrupt:
        print("\nStream interrupted by user")
    finally:
        cap.release()
        if show_stream:
            cv2.destroyAllWindows()
        # Cleanup inference engine
        if inferencer is not None:
            try:
                del inferencer
            except:
                pass

        elapsed = time.time() - start_time
        print("="*60)
        print(f"Stream Statistics:")
        print(f"  Total frames processed: {frame_count}")
        print(f"  Frames with detections: {detection_count}")
        print(f"  Duration: {elapsed:.2f} sec")
        if inference_times:
            print(f"  Average inference time: {np.mean(inference_times):.2f} ms")
            print(f"  Theoretical max FPS: {1000/np.mean(inference_times):.1f}")
        print(f"  Error log: camera_errors.log")
        print("="*60)

    return True


def main():
    parser = argparse.ArgumentParser(description='Real-time fabric defect detection on RTSP stream')
    parser.add_argument('--rtsp', type=str, required=True,
                       help='RTSP stream URL (e.g., rtsp://admin:admin@192.168.1.100:554/stream1)')
    parser.add_argument('--engine', type=str, required=True,
                       help='Path to TensorRT engine file')
    parser.add_argument('--conf', type=float, default=0.3,
                       help='Confidence threshold (default: 0.3)')
    parser.add_argument('--no-display', action='store_true',
                       help='Do not display video (headless mode)')
    parser.add_argument('--save', action='store_true',
                       help='Save frames with detections')
    parser.add_argument('--output', type=str, default='detected_frames',
                       help='Output folder for detected frames (default: detected_frames)')
    parser.add_argument('--skip', type=int, default=1,
                       help='Process every Nth frame for faster FPS (1=all, 2=every other, etc.)')
    
    args = parser.parse_args()
    
    success = process_rtsp_stream(
        args.rtsp,
        args.engine,
        args.conf,
        show_stream=not args.no_display,
        save_detections=args.save,
        output_folder=args.output,
        skip_frames=args.skip
    )
    
    # Exit with error code if connection failed
    if not success:
        sys.exit(1)


if __name__ == '__main__':
    main()

