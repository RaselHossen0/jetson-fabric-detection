#!/usr/bin/env python3
"""
Fast RTSP Inference - No Post-processing
Saves raw detection results to JSON for later post-processing
This increases FPS by skipping drawing operations
"""

import cv2
import argparse
import sys
import time
import numpy as np
import os
import json
from datetime import datetime
import warnings
import logging

# Suppress H.264 warnings
os.environ['OPENCV_FFMPEG_LOGLEVEL'] = '-8'
warnings.filterwarnings('ignore')

# Add parent directory to path
_script_dir = os.path.dirname(os.path.abspath(__file__))
_parent_dir = os.path.dirname(_script_dir)
sys.path.insert(0, _parent_dir)

try:
    from inference_engine import YOLOv8TensorRTInference, CLASS_NAMES
except ImportError as e:
    print(f"Error: inference_engine.py not found: {e}")
    sys.exit(1)


def setup_error_logging(log_file="camera_errors.log"):
    """Setup error logging to file"""
    log_dir = os.path.dirname(log_file) if os.path.dirname(log_file) else "."
    if log_dir and not os.path.exists(log_dir):
        os.makedirs(log_dir, exist_ok=True)
    
    logger = logging.getLogger('camera_errors')
    logger.setLevel(logging.ERROR)
    logger.handlers = []
    
    file_handler = logging.FileHandler(log_file, mode='a')
    file_handler.setLevel(logging.ERROR)
    file_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(file_formatter)
    logger.addHandler(file_handler)
    
    return logger


def process_rtsp_stream_fast(rtsp_url, engine_path, conf_threshold=0.3, output_folder="detections_raw", skip_frames=1, save_frames=True):
    """
    Fast RTSP inference - saves detections to JSON without drawing
    
    Args:
        rtsp_url: RTSP stream URL
        engine_path: Path to TensorRT engine file
        conf_threshold: Confidence threshold
        output_folder: Folder to save JSON results and frames
        skip_frames: Process every Nth frame
        save_frames: Whether to save frame images (False = JSON only, faster)
    """
    error_logger = setup_error_logging("camera_errors.log")
    
    # Create output folders
    os.makedirs(output_folder, exist_ok=True)
    frames_folder = os.path.join(output_folder, "frames")
    if save_frames:
        os.makedirs(frames_folder, exist_ok=True)
    
    print("=" * 60)
    print("Fast RTSP Inference - No Post-processing")
    print("=" * 60)
    print(f"RTSP URL: {rtsp_url}")
    print(f"Model: {engine_path}")
    print(f"Confidence threshold: {conf_threshold}")
    print(f"Output folder: {output_folder}/")
    print(f"Frame skipping: {skip_frames}")
    print(f"Save frames: {'Yes' if save_frames else 'No (JSON only - Maximum speed)'}")
    print("=" * 60)
    
    # Initialize inference engine
    try:
        print("\nLoading inference engine...")
        inferencer = YOLOv8TensorRTInference(engine_path, conf_threshold)
        print("✅ Inference engine loaded!")
    except Exception as e:
        print(f"❌ Error loading inference engine: {e}")
        return False
    
    # Connect to RTSP stream with GStreamer hardware acceleration
    print(f"\nConnecting to RTSP stream...")
    
    cap = None
    
    # Try GStreamer with hardware decoding first (best for Jetson)
    if hasattr(cv2, 'CAP_GSTREAMER'):
        print("  Trying GStreamer with hardware decoding...")
        try:
            gst_pipeline = (
                f'rtspsrc location="{rtsp_url}" protocols=tcp latency=100 '
                f'drop-on-latency=true ! '
                f'queue max-size-buffers=2 leaky=downstream ! '
                f'rtph264depay ! h264parse ! omxh264dec ! '
                f'nvvidconv ! video/x-raw,format=BGRx ! '
                f'videoconvert ! video/x-raw,format=BGR ! '
                f'appsink drop=true max-buffers=2'
            )
            cap = cv2.VideoCapture(gst_pipeline, cv2.CAP_GSTREAMER)
            
            if cap.isOpened():
                print(f"✅ Connected using GStreamer (hardware accelerated)")
            else:
                if cap:
                    cap.release()
                cap = None
        except Exception as e:
            if cap:
                cap.release()
            cap = None
            print(f"  GStreamer failed: {e}")
    
    # Fallback to FFMPEG if GStreamer failed
    if cap is None or not cap.isOpened():
        print("  Trying FFMPEG backend...")
        rtsp_options = "?rtsp_transport=tcp&timeout=5000000"
        
        if '?' in rtsp_url:
            rtsp_url_with_options = rtsp_url + "&rtsp_transport=tcp&timeout=5000000"
        else:
            rtsp_url_with_options = rtsp_url + rtsp_options
        
        try:
            if hasattr(cv2, 'CAP_FFMPEG'):
                cap = cv2.VideoCapture(rtsp_url_with_options, cv2.CAP_FFMPEG)
            else:
                cap = cv2.VideoCapture(rtsp_url_with_options)
            
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                print(f"✅ Connected using FFMPEG")
            else:
                cap = cv2.VideoCapture(rtsp_url)
                if cap.isOpened():
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    print(f"✅ Connected using default backend")
        except Exception as e:
            print(f"  FFMPEG failed: {e}")
    
    if not cap.isOpened():
        error_msg = f"Could not open RTSP stream: {rtsp_url}"
        error_logger.error(error_msg)
        print(f"\n❌ Error: {error_msg}")
        return False
    
    # Verify connection
    print("  Verifying connection...")
    test_success = False
    for attempt in range(10):
        ret, test_frame = cap.read()
        if ret and test_frame is not None:
            test_success = True
            break
        time.sleep(0.2)
    
    if not test_success:
        error_msg = "Cannot read frames from RTSP stream"
        error_logger.error(error_msg)
        print(f"\n❌ Error: {error_msg}")
        cap.release()
        return False
    
    print("✅ RTSP stream connected!")
    
    # Initialize tracking
    frame_count = 0  # Processed frames
    total_frames_read = 0  # Total frames read from camera (including skipped)
    detection_count = 0
    start_time = time.time()
    inference_times = []
    results = []
    
    # Main processing loop
    try:
        consecutive_failures = 0
        max_failures = 300
        last_success_time = time.time()
        frame_skip_counter = 0
        
        while True:
            ret, frame = cap.read()
            total_frames_read += 1  # Count every frame read
            
            if not ret or frame is None:
                consecutive_failures += 1
                time_since_success = time.time() - last_success_time
                
                if frame_count == 0 and consecutive_failures > 200 and time_since_success > 5:
                    print(f"\n❌ Never received frames. Exiting...")
                    break
                
                if consecutive_failures > max_failures and time_since_success > 5:
                    print(f"\n❌ Too many failures ({consecutive_failures}). Exiting...")
                    break
                
                time.sleep(0.01)
                continue
            
            consecutive_failures = 0
            last_success_time = time.time()
            
            # Skip frames if needed
            frame_skip_counter += 1
            if frame_skip_counter < skip_frames:
                continue
            frame_skip_counter = 0
            
            frame_count += 1
            
            # Run inference
            inference_start = time.time()
            try:
                detections = inferencer.infer_frame(frame)
                inference_time = (time.time() - inference_start) * 1000
                inference_times.append(inference_time)
            except Exception as e:
                error_logger.error(f"Inference error on frame {frame_count}: {e}")
                detections = []
                inference_time = 0
            
            # Save frame if detections found
            if len(detections) > 0:
                detection_count += 1
                
                # Conditionally save raw frame
                frame_filename = None
                if save_frames:
                    frame_filename = f"frame_{frame_count:06d}.jpg"
                    frame_path = os.path.join(frames_folder, frame_filename)
                    cv2.imwrite(frame_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                
                # Prepare detection data
                detection_data = {
                    "frame_number": frame_count,
                    "timestamp": datetime.now().isoformat(),
                    "frame_file": frame_filename,
                    "num_detections": len(detections),
                    "inference_time_ms": inference_time,
                    "detections": []
                }
                
                for det in detections:
                    x1, y1, x2, y2, conf, class_id = det
                    class_id = int(class_id)
                    class_name = CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else f"Class {class_id}"
                    
                    detection_data["detections"].append({
                        "class_id": class_id,
                        "class_name": class_name,
                        "confidence": float(conf),
                        "bbox": [int(x1), int(y1), int(x2), int(y2)]
                    })
                
                results.append(detection_data)
                
                # Print progress
                if detection_count % 10 == 1 or detection_count <= 5:
                    print(f"💾 Frame {frame_count}: {len(detections)} detections saved")
            
            # Print progress every 30 frames
            if frame_count % 30 == 0:
                elapsed = time.time() - start_time
                camera_fps = total_frames_read / elapsed if elapsed > 0 else 0
                processing_fps = frame_count / elapsed if elapsed > 0 else 0
                avg_inference = np.mean(inference_times[-30:]) if inference_times else 0
                print(f"📊 Processed: {frame_count} | Camera FPS: {camera_fps:.1f} | Processing FPS: {processing_fps:.1f} | Inference: {avg_inference:.0f}ms | Detections: {detection_count}")
            
            # Save results periodically (every 100 detections or every 5 seconds)
            if len(results) >= 100 or (time.time() - start_time) % 5 < 0.1:
                save_results(results, output_folder)
                results = []  # Clear after saving
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user")
    except Exception as e:
        error_logger.error(f"Unexpected error: {e}")
        print(f"\n❌ Error: {e}")
    finally:
        # Save remaining results
        if results:
            save_results(results, output_folder)
        
        # Save final summary
        elapsed = time.time() - start_time
        camera_fps = total_frames_read / elapsed if elapsed > 0 else 0
        processing_fps = frame_count / elapsed if elapsed > 0 else 0
        
        summary = {
            "total_frames_read": total_frames_read,
            "frames_processed": frame_count,
            "frames_with_detections": detection_count,
            "duration_seconds": elapsed,
            "camera_fps": camera_fps,
            "processing_fps": processing_fps,
            "detection_fps": detection_count / elapsed if elapsed > 0 else 0,
            "skip_frames": skip_frames,
            "avg_inference_time_ms": np.mean(inference_times) if inference_times else 0,
            "min_inference_time_ms": np.min(inference_times) if inference_times else 0,
            "max_inference_time_ms": np.max(inference_times) if inference_times else 0
        }
        
        summary_path = os.path.join(output_folder, "summary.json")
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"\n" + "=" * 60)
        print("Stream Statistics:")
        print("=" * 60)
        print(f"  Total frames read from camera: {total_frames_read}")
        print(f"  Frames processed: {frame_count}")
        print(f"  Frames with detections: {detection_count}")
        print(f"  Duration: {elapsed:.2f}s")
        print(f"\n  🎥 Camera FPS: {camera_fps:.2f} (frames read from RTSP)")
        print(f"  🔧 Processing FPS: {processing_fps:.2f} (frames actually processed)")
        print(f"  🎯 Detection FPS: {summary['detection_fps']:.2f} (frames with defects)")
        if inference_times:
            print(f"\n  ⚡ Inference time: avg={summary['avg_inference_time_ms']:.1f}ms, min={summary['min_inference_time_ms']:.1f}ms, max={summary['max_inference_time_ms']:.1f}ms")
            theoretical_max = 1000 / summary['avg_inference_time_ms'] if summary['avg_inference_time_ms'] > 0 else 0
            print(f"  📈 Theoretical max FPS (inference only): {theoretical_max:.1f}")
        if skip_frames > 1:
            print(f"\n  ℹ️  Frame skipping enabled: processing every {skip_frames} frame(s)")
        print(f"\n  💾 Results saved to: {output_folder}/")
        print(f"  📄 Summary saved to: {summary_path}")
        print("=" * 60)
        
        cap.release()
        
        # Cleanup inference engine
        if inferencer:
            try:
                del inferencer
            except:
                pass
        
        # Proper CUDA context cleanup to prevent errors on exit
        try:
            import pycuda.driver as cuda
            import pycuda.autoinit
            
            try:
                current_context = cuda.Context.get_current()
                if current_context is not None:
                    cuda.Context.synchronize()
                    current_context.detach()
                    if hasattr(pycuda.autoinit, 'context'):
                        pycuda.autoinit.context = None
            except cuda.LogicError:
                pass
            except Exception:
                pass
        except ImportError:
            pass
        except Exception:
            pass
    
    return True


def save_results(results, output_folder):
    """Save detection results to JSON file"""
    if not results:
        return
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = os.path.join(output_folder, f"detections_{timestamp}.json")
    
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"  💾 Saved {len(results)} detection results to {results_file}")


def main():
    parser = argparse.ArgumentParser(description='Fast RTSP inference - saves detections to JSON')
    parser.add_argument('--rtsp', type=str, required=True, help='RTSP stream URL')
    parser.add_argument('--engine', type=str, required=True, help='Path to TensorRT engine file')
    parser.add_argument('--conf', type=float, default=0.3, help='Confidence threshold (default: 0.3)')
    parser.add_argument('--output', type=str, default='detections_raw', help='Output folder (default: detections_raw)')
    parser.add_argument('--skip', type=int, default=1, help='Process every Nth frame (default: 1)')
    parser.add_argument('--no-save-frames', action='store_true', help='Do not save frame images (JSON only, faster)')
    
    args = parser.parse_args()
    
    success = process_rtsp_stream_fast(
        args.rtsp,
        args.engine,
        args.conf,
        args.output,
        args.skip,
        save_frames=not args.no_save_frames
    )
    
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()

