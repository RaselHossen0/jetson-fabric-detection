#!/usr/bin/env python3
"""
Fast Camera Inference for Fabric Defect Detection
Optimized for maximum FPS with single-threaded processing (TensorRT requires single-threaded access)
"""

import cv2
import argparse
import sys
import os
import time
import numpy as np
import json
from pathlib import Path
from datetime import datetime
from collections import deque
import warnings
import contextlib

# Suppress warnings
warnings.filterwarnings('ignore')
os.environ['OPENCV_FFMPEG_LOGLEVEL'] = '-8'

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

# Add parent directory to path
_script_dir = os.path.dirname(os.path.abspath(__file__))
_parent_dir = os.path.dirname(_script_dir)
sys.path.insert(0, _parent_dir)

try:
    from inference_engine import YOLOv8TensorRTInference, CLASS_NAMES
except ImportError as e:
    print(f"Error: inference_engine.py not found: {e}")
    sys.exit(1)


class FastCameraInference:
    """Fast multi-threaded camera inference"""
    
    def __init__(self, camera_source, engine_path, conf_threshold=0.3, 
                 output_folder="detections_fast", skip_frames=1):
        self.camera_source = camera_source
        self.engine_path = engine_path
        self.conf_threshold = conf_threshold
        self.output_folder = output_folder
        self.skip_frames = skip_frames
        
        # Create output folders
        os.makedirs(output_folder, exist_ok=True)
        self.frames_folder = os.path.join(output_folder, "frames")
        os.makedirs(self.frames_folder, exist_ok=True)
        
        # Control flag
        self.running = False
        
        # Statistics
        self.stats = {
            'frames_read': 0,
            'frames_processed': 0,
            'frames_with_detections': 0,
            'inference_times': deque(maxlen=100),
            'frame_read_times': deque(maxlen=100),
            'start_time': None,
            'last_detection_time': None,
            'detections': []
        }
        
        # Initialize inference engine
        print("Loading inference engine...")
        self.inferencer = YOLOv8TensorRTInference(engine_path, conf_threshold)
        print("✅ Inference engine loaded!")
    
    def process_frames(self, cap):
        """Single-threaded frame processing loop - optimized for speed"""
        frame_count = 0
        frame_skip_counter = 0
        last_stats_time = time.time()
        
        while self.running:
            # Read frame
            read_start = time.time()
            with suppress_stderr():
                ret, frame = cap.read()
            
            if not ret or frame is None:
                time.sleep(0.001)
                continue
            
            read_time = (time.time() - read_start) * 1000
            self.stats['frame_read_times'].append(read_time)
            self.stats['frames_read'] += 1
            frame_count += 1
            
            # Frame skipping
            frame_skip_counter += 1
            if frame_skip_counter < self.skip_frames:
                continue
            frame_skip_counter = 0
            
            # Run inference (single-threaded - no lock needed)
            inference_start = time.time()
            try:
                detections = self.inferencer.infer_frame(frame)
                inference_time = (time.time() - inference_start) * 1000
                self.stats['inference_times'].append(inference_time)
            except Exception as e:
                # Only print errors occasionally to avoid spam
                if frame_count % 100 == 0:
                    print(f"⚠️  Inference error on frame {frame_count}: {e}")
                detections = []
                inference_time = 0
            
            self.stats['frames_processed'] += 1
            
            # Save if detections found
            if len(detections) > 0:
                self.stats['frames_with_detections'] += 1
                self.stats['last_detection_time'] = time.time()
                
                # Save frame
                frame_filename = f"frame_{frame_count:06d}.jpg"
                frame_path = os.path.join(self.frames_folder, frame_filename)
                cv2.imwrite(frame_path, frame)
                
                # Prepare detection data
                frame_detections = {
                    "frame_number": frame_count,
                    "timestamp": time.time(),
                    "inference_time_ms": inference_time,
                    "num_detections": len(detections),
                    "detections": []
                }
                
                for det in detections:
                    x1, y1, x2, y2, conf, class_id = det
                    class_id = int(class_id)
                    class_name = CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else f"Class {class_id}"
                    frame_detections["detections"].append({
                        "class_id": class_id,
                        "class_name": class_name,
                        "confidence": float(conf),
                        "bbox": [int(x1), int(y1), int(x2), int(y2)]
                    })
                
                self.stats['detections'].append(frame_detections)
            
            # Print stats periodically
            current_time = time.time()
            if current_time - last_stats_time >= 2.0:
                elapsed = current_time - self.stats['start_time']
                if elapsed > 0.1:
                    read_fps = self.stats['frames_read'] / elapsed
                    process_fps = self.stats['frames_processed'] / elapsed
                    detection_fps = self.stats['frames_with_detections'] / elapsed
                    # Get last 30 inference times (deque supports slicing in Python 3.6+)
                    if len(self.stats['inference_times']) > 0:
                        recent_times = list(self.stats['inference_times'])[-30:]
                        avg_inference = np.mean(recent_times)
                    else:
                        avg_inference = 0
                    
                    time_since_detection = ""
                    if self.stats['last_detection_time']:
                        time_since = current_time - self.stats['last_detection_time']
                        time_since_detection = f"{time_since:.1f}s ago"
                    else:
                        time_since_detection = "None yet"
                    
                    print(f"\r[Stats] Read: {read_fps:.1f} FPS | Process: {process_fps:.1f} FPS | "
                          f"Detections: {detection_fps:.1f} FPS | "
                          f"Inference: {avg_inference:.1f}ms | "
                          f"Last detection: {time_since_detection}",
                          end='', flush=True)
                    last_stats_time = current_time
    
    def start(self):
        """Start inference processing"""
        print("=" * 60)
        print("Fast Camera Inference")
        print("=" * 60)
        print(f"Camera source: {self.camera_source}")
        print(f"Model: {self.engine_path}")
        print(f"Confidence threshold: {self.conf_threshold}")
        print(f"Output folder: {self.output_folder}/")
        print(f"Frame skipping: {self.skip_frames}")
        print("=" * 60)
        
        # Open camera
        print(f"\nConnecting to camera...")
        cap = None
        
        if self.camera_source.isdigit():
            # USB camera index
            cap = cv2.VideoCapture(int(self.camera_source))
        else:
            # RTSP URL or video file - use robust connection logic
            if self.camera_source.startswith('rtsp://'):
                # Try multiple backends for RTSP (same as rtsp_inference.py)
                # Try FFMPEG first (it works better for RTSP)
                backends = []
                if hasattr(cv2, 'CAP_FFMPEG'):
                    backends.append(cv2.CAP_FFMPEG)  # Try FFMPEG first
                if hasattr(cv2, 'CAP_GSTREAMER'):
                    backends.append(cv2.CAP_GSTREAMER)  # GStreamer as fallback
                
                rtsp_options = "?rtsp_transport=tcp&timeout=5000000"
                rtsp_url_with_options = self.camera_source + rtsp_options
                
                # Try each backend (DON'T suppress stderr when opening - only when reading)
                # Match exact logic from rtsp_inference.py
                for backend in backends:
                    try:
                        backend_name = "FFMPEG" if backend == cv2.CAP_FFMPEG else "GStreamer"
                        print(f"  Trying backend {backend} ({backend_name})...")
                        # Try with options first
                        cap = cv2.VideoCapture(rtsp_url_with_options, backend)
                        if not cap.isOpened():
                            # Try without options as fallback
                            cap = cv2.VideoCapture(self.camera_source, backend)
                        
                        if cap.isOpened():
                            # Set buffer size to reduce latency
                            try:
                                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                            except:
                                pass
                            print(f"✅ Connected using backend: {backend} ({backend_name})")
                            break
                        else:
                            if cap:
                                cap.release()
                            cap = None
                    except Exception as e:
                        if cap:
                            try:
                                cap.release()
                            except:
                                pass
                        cap = None
                        print(f"  Backend {backend} ({backend_name}) failed: {e}")
                
                # Fallback to default backend with options
                if cap is None or not cap.isOpened():
                    print("  Trying default backend with RTSP options...")
                    try:
                        cap = cv2.VideoCapture(rtsp_url_with_options)
                        if not cap.isOpened():
                            cap.release()
                            cap = cv2.VideoCapture(self.camera_source)
                        if cap.isOpened():
                            try:
                                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                                # Verify connection by getting a property
                                _ = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
                                print("✅ Connected using default backend")
                            except:
                                if cap:
                                    cap.release()
                                cap = None
                    except Exception as e:
                        if cap:
                            try:
                                cap.release()
                            except:
                                pass
                        cap = None
                        print(f"  Default backend failed: {e}")
            else:
                # Regular video file
                cap = cv2.VideoCapture(self.camera_source)
        
        if not cap.isOpened():
            print(f"❌ Error: Could not open camera source: {self.camera_source}")
            return False
        
        # Verify connection by reading a test frame (especially for RTSP)
        if self.camera_source.startswith('rtsp://'):
            print("  Verifying connection by reading a test frame...")
            test_success = False
            test_frame = None
            for attempt in range(10):
                with suppress_stderr():  # Suppress H.264 warnings when reading
                    ret, test_frame = cap.read()
                if ret and test_frame is not None:
                    test_success = True
                    print(f"  ✅ Successfully read test frame (attempt {attempt + 1})")
                    break
                time.sleep(0.2)  # Wait 200ms between attempts
            
            if not test_success:
                print(f"❌ Error: Cannot read frames from RTSP stream after 10 attempts")
                print("The connection opened but frames cannot be read.")
                print("Possible issues:")
                print("  1. RTSP URL may be incorrect")
                print("  2. Camera may require different authentication")
                print("  3. Network connectivity issues")
                print("  4. Camera may not be streaming")
                cap.release()
                return False
            
            print("✅ RTSP stream connected and verified!")
        
        # Get camera properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        # If resolution is 0x0, try to get from test frame
        if (width == 0 or height == 0) and 'test_frame' in locals() and test_frame is not None:
            height, width = test_frame.shape[:2]
        
        print(f"Camera properties:")
        print(f"  Resolution: {width}x{height}")
        print(f"  FPS: {fps if fps > 0 else 'Unknown'}")
        print(f"\nStarting inference...")
        print("Press Ctrl+C to stop\n")
        
        # Start processing
        self.running = True
        self.stats['start_time'] = time.time()
        
        try:
            self.process_frames(cap)
        except KeyboardInterrupt:
            print("\n\n⚠️  Interrupted by user")
        finally:
            self.stop(cap)
    
    def stop(self, cap):
        """Stop inference and cleanup"""
        print("\n\nStopping inference...")
        self.running = False
        
        cap.release()
        
        # Cleanup inference engine to prevent CUDA context errors
        if hasattr(self, 'inferencer') and self.inferencer is not None:
            try:
                # Cleanup CUDA resources
                if hasattr(self.inferencer, 'stream') and self.inferencer.stream:
                    try:
                        self.inferencer.stream.free()
                    except:
                        pass
                if hasattr(self.inferencer, 'context') and self.inferencer.context:
                    try:
                        self.inferencer.context = None
                    except:
                        pass
                if hasattr(self.inferencer, 'engine') and self.inferencer.engine:
                    try:
                        self.inferencer.engine = None
                    except:
                        pass
                del self.inferencer
            except Exception as e:
                pass  # Silently ignore cleanup errors
        
        # Don't manually pop CUDA context - let pycuda.autoinit handle it
        # Manual context popping can cause errors if context is already cleaned up
        
        # Save results
        self.save_results()
        
        # Print final statistics
        self.print_final_stats()
    
    def save_results(self):
        """Save detection results to JSON"""
        if not self.stats['detections']:
            print("No detections found to save.")
            return
        
        # Save individual detection files
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save all detections
        all_detections_file = os.path.join(self.output_folder, f"detections_{timestamp}.json")
        with open(all_detections_file, 'w') as f:
            json.dump(self.stats['detections'], f, indent=2)
        
        # Save summary
        elapsed = time.time() - self.stats['start_time']
        summary = {
            "total_frames_read": self.stats['frames_read'],
            "total_frames_processed": self.stats['frames_processed'],
            "frames_with_detections": self.stats['frames_with_detections'],
            "total_detections": sum(len(d['detections']) for d in self.stats['detections']),
            "duration_seconds": elapsed,
            "read_fps": self.stats['frames_read'] / elapsed if elapsed > 0 else 0,
            "process_fps": self.stats['frames_processed'] / elapsed if elapsed > 0 else 0,
            "detection_fps": self.stats['frames_with_detections'] / elapsed if elapsed > 0 else 0,
            "avg_inference_time_ms": np.mean(self.stats['inference_times']) if self.stats['inference_times'] else 0,
            "min_inference_time_ms": np.min(self.stats['inference_times']) if self.stats['inference_times'] else 0,
            "max_inference_time_ms": np.max(self.stats['inference_times']) if self.stats['inference_times'] else 0,
            "timestamp": timestamp
        }
        
        summary_file = os.path.join(self.output_folder, "summary.json")
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"\n💾 Results saved:")
        print(f"   Detections: {all_detections_file}")
        print(f"   Summary: {summary_file}")
    
    def print_final_stats(self):
        """Print final statistics"""
        elapsed = time.time() - self.stats['start_time']
        
        print("\n" + "=" * 60)
        print("Final Statistics")
        print("=" * 60)
        print(f"Total frames read: {self.stats['frames_read']}")
        print(f"Total frames processed: {self.stats['frames_processed']}")
        print(f"Frames with detections: {self.stats['frames_with_detections']}")
        print(f"Total detections: {sum(len(d['detections']) for d in self.stats['detections'])}")
        print(f"Duration: {elapsed:.2f} seconds")
        
        if elapsed > 0:
            print(f"Read FPS: {self.stats['frames_read'] / elapsed:.2f}")
            print(f"Process FPS: {self.stats['frames_processed'] / elapsed:.2f}")
            print(f"Detection FPS: {self.stats['frames_with_detections'] / elapsed:.2f}")
        
        if self.stats['inference_times']:
            print(f"Inference time: avg={np.mean(self.stats['inference_times']):.2f}ms, "
                  f"min={np.min(self.stats['inference_times']):.2f}ms, "
                  f"max={np.max(self.stats['inference_times']):.2f}ms")
        print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description='Fast multi-threaded camera inference for fabric defect detection',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # USB camera (index 0)
  /usr/bin/python3.6 inference/camera_inference_fast.py --camera 0 --engine models/model.engine
  
  # RTSP stream
  /usr/bin/python3.6 inference/camera_inference_fast.py --camera rtsp://admin:admin@192.168.42.1:554/live --engine models/model.engine
  
  # With frame skipping (process every 3rd frame)
  /usr/bin/python3.6 inference/camera_inference_fast.py --camera 0 --engine models/model.engine --skip 3
        """
    )
    
    parser.add_argument('--camera', type=str, required=True,
                       help='Camera source: USB camera index (0, 1, 2...) or RTSP URL')
    parser.add_argument('--engine', type=str, required=True,
                       help='Path to TensorRT engine file')
    parser.add_argument('--conf', type=float, default=0.3,
                       help='Confidence threshold (default: 0.3)')
    parser.add_argument('--output', type=str, default='detections_fast',
                       help='Output folder for results (default: detections_fast)')
    parser.add_argument('--skip', type=int, default=1,
                       help='Process every Nth frame (default: 1, process all frames)')
    
    args = parser.parse_args()
    
    # Validate arguments
    if args.skip < 1:
        print("Error: --skip must be >= 1")
        sys.exit(1)
    
    # Create inference instance
    inference = FastCameraInference(
        camera_source=args.camera,
        engine_path=args.engine,
        conf_threshold=args.conf,
        output_folder=args.output,
        skip_frames=args.skip
    )
    
    # Start inference
    success = inference.start()
    
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()

