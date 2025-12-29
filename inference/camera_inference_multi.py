#!/usr/bin/env python3
"""
Multi-Protocol Camera Inference for Fabric Defect Detection
Supports RTSP, HTTP MJPEG, and Socket connections
HTTP MJPEG is typically faster than RTSP for Seeed Studio cameras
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
import requests
from threading import Thread
import queue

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


class MJPEGStream:
    """HTTP MJPEG stream reader - faster than RTSP for Seeed Studio cameras"""
    def __init__(self, url, timeout=5):
        self.url = url
        self.timeout = timeout
        self.session = None
        self.stream = None
        self.frame_queue = queue.Queue(maxsize=2)  # Keep only latest frame
        self.running = False
        self.reader_thread = None
        
    def open(self):
        """Open MJPEG stream using requests library"""
        try:
            self.session = requests.Session()
            # Set timeout for connection
            self.stream = self.session.get(self.url, stream=True, timeout=self.timeout)
            self.stream.raise_for_status()
            
            # Start background thread to read frames
            self.running = True
            self.reader_thread = Thread(target=self._read_stream, daemon=True)
            self.reader_thread.start()
            
            # Wait a moment for first frame
            time.sleep(0.5)
            return True
        except Exception as e:
            print(f"  MJPEG connection failed: {e}")
            return False
    
    def _read_stream(self):
        """Background thread to continuously read MJPEG stream"""
        jpeg_data = b''
        in_jpeg = False
        
        try:
            for chunk in self.stream.iter_content(chunk_size=8192):
                if not self.running or not chunk:
                    break
                
                # Look for JPEG start marker (0xFF 0xD8)
                if b'\xff\xd8' in chunk:
                    start_idx = chunk.find(b'\xff\xd8')
                    jpeg_data = chunk[start_idx:]
                    in_jpeg = True
                
                if in_jpeg:
                    jpeg_data += chunk
                    # Look for JPEG end marker (0xFF 0xD9)
                    if b'\xff\xd9' in jpeg_data:
                        end_idx = jpeg_data.find(b'\xff\xd9') + 2
                        jpeg_frame = jpeg_data[:end_idx]
                        
                        # Decode JPEG to numpy array
                        try:
                            nparr = np.frombuffer(jpeg_frame, np.uint8)
                            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                            
                            if frame is not None:
                                # Put frame in queue (drop old if full)
                                try:
                                    self.frame_queue.put_nowait(frame)
                                except queue.Full:
                                    # Remove old frame and add new one
                                    try:
                                        self.frame_queue.get_nowait()
                                        self.frame_queue.put_nowait(frame)
                                    except queue.Empty:
                                        pass
                        except Exception as e:
                            pass  # Skip corrupted frames
                        
                        # Reset for next frame
                        jpeg_data = jpeg_data[end_idx:]
                        in_jpeg = False
        except Exception as e:
            pass  # Stream ended or error
    
    def read_frame(self):
        """Read a single frame from MJPEG stream"""
        if not self.running:
            return False, None
        
        try:
            frame = self.frame_queue.get(timeout=0.1)
            return True, frame
        except queue.Empty:
            return False, None
    
    def release(self):
        """Close stream"""
        self.running = False
        if self.stream:
            try:
                self.stream.close()
            except:
                pass
        if self.session:
            try:
                self.session.close()
            except:
                pass
        if self.reader_thread:
            self.reader_thread.join(timeout=1)


class FastCameraInference:
    """Fast camera inference with multiple connection methods"""
    
    def __init__(self, camera_source, engine_path, conf_threshold=0.3, 
                 output_folder="detections_fast", skip_frames=1, connection_type="auto"):
        self.camera_source = camera_source
        self.engine_path = engine_path
        self.conf_threshold = conf_threshold
        self.output_folder = output_folder
        self.skip_frames = skip_frames
        self.connection_type = connection_type  # "auto", "rtsp", "mjpeg", "socket"
        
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
    
    def detect_connection_type(self, source):
        """Auto-detect connection type from URL"""
        if source.startswith('rtsp://'):
            return 'rtsp'
        elif source.startswith('http://') or source.startswith('https://'):
            if 'mjpeg' in source.lower() or 'stream' in source.lower():
                return 'mjpeg'
            return 'mjpeg'  # Assume HTTP is MJPEG for cameras
        elif source.startswith('socket://') or ':' in source and not source.startswith('http'):
            return 'socket'
        elif source.isdigit():
            return 'usb'
        else:
            return 'rtsp'  # Default
    
    def connect_rtsp(self, rtsp_url):
        """Connect via RTSP - match exact logic from rtsp_inference.py"""
        print("  Connecting via RTSP...")
        backends = []
        if hasattr(cv2, 'CAP_FFMPEG'):
            backends.append(cv2.CAP_FFMPEG)
        if hasattr(cv2, 'CAP_GSTREAMER'):
            backends.append(cv2.CAP_GSTREAMER)
        
        rtsp_options = "?rtsp_transport=tcp&timeout=5000000"
        rtsp_url_with_options = rtsp_url + rtsp_options
        
        cap = None
        for backend in backends:
            try:
                backend_name = "FFMPEG" if backend == cv2.CAP_FFMPEG else "GStreamer"
                print(f"    Trying backend {backend} ({backend_name})...")
                # Try with options first
                cap = cv2.VideoCapture(rtsp_url_with_options, backend)
                if not cap.isOpened():
                    # Try without options as fallback
                    cap = cv2.VideoCapture(rtsp_url, backend)
                
                if cap.isOpened():
                    # Set buffer size to reduce latency
                    try:
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    except:
                        pass
                    print(f"    ✅ Connected using backend: {backend} ({backend_name})")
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
                print(f"    Backend {backend} ({backend_name}) failed: {e}")
        
        # Fallback to default backend with options
        if cap is None or not cap.isOpened():
            print("    Trying default backend with RTSP options...")
            cap = cv2.VideoCapture(rtsp_url_with_options)
            if not cap.isOpened():
                cap = cv2.VideoCapture(rtsp_url)
        
        return cap if (cap and cap.isOpened()) else None
    
    def connect_mjpeg(self, url):
        """Connect via HTTP MJPEG stream (faster than RTSP)"""
        print("  Connecting via HTTP MJPEG stream...")
        print(f"    URL: {url}")
        
        # Try common MJPEG endpoints for Seeed Studio cameras
        mjpeg_urls = [
            url,
            url.replace('/live', '/mjpeg'),
            url.replace('/live', '/stream'),
            url.replace('/live', '/video'),
            f"http://{url.split('@')[1] if '@' in url else url.split('//')[1]}/mjpeg",
        ]
        
        # Extract IP and credentials if RTSP URL format
        if url.startswith('rtsp://'):
            # Convert RTSP URL to HTTP MJPEG
            parts = url.replace('rtsp://', '').split('@')
            if len(parts) == 2:
                creds, rest = parts
                ip_port = rest.split('/')[0]
                ip = ip_port.split(':')[0]
                mjpeg_urls.insert(0, f"http://{creds}@{ip}/mjpeg")
                mjpeg_urls.insert(1, f"http://{creds}@{ip}/stream")
                mjpeg_urls.insert(2, f"http://{creds}@{ip}/video")
        
        for mjpeg_url in mjpeg_urls:
            try:
                print(f"    Trying: {mjpeg_url}")
                stream = MJPEGStream(mjpeg_url)
                if stream.open():
                    # Test read
                    ret, frame = stream.read_frame()
                    if ret and frame is not None:
                        print(f"    ✅ Connected to MJPEG stream")
                        return stream
                    stream.release()
            except Exception as e:
                print(f"    Failed: {e}")
                continue
        
        return None
    
    def connect_camera(self):
        """Connect to camera using best available method"""
        print(f"\nConnecting to camera...")
        print(f"Source: {self.camera_source}")
        print(f"Connection type: {self.connection_type}")
        
        # Auto-detect connection type if needed
        if self.connection_type == "auto":
            detected_type = self.detect_connection_type(self.camera_source)
            print(f"Auto-detected: {detected_type}")
            self.connection_type = detected_type
        
        cap = None
        mjpeg_stream = None
        
        if self.camera_source.isdigit():
            # USB camera
            print("  Connecting to USB camera...")
            cap = cv2.VideoCapture(int(self.camera_source))
        elif self.connection_type == "mjpeg":
            # Try MJPEG first (fastest)
            mjpeg_stream = self.connect_mjpeg(self.camera_source)
            if mjpeg_stream is None:
                print("  ⚠️  MJPEG failed, falling back to RTSP...")
                self.connection_type = "rtsp"
        
        if self.connection_type == "rtsp" and cap is None and mjpeg_stream is None:
            cap = self.connect_rtsp(self.camera_source)
        
        if cap is None and mjpeg_stream is None:
            print(f"❌ Error: Could not connect to camera")
            return None, None
        
        # Verify connection
        if cap:
            print("  Verifying RTSP connection...")
            test_success = False
            test_frame = None
            for attempt in range(10):
                with suppress_stderr():
                    ret, test_frame = cap.read()
                if ret and test_frame is not None:
                    test_success = True
                    print(f"  ✅ Successfully read test frame (attempt {attempt + 1})")
                    break
                time.sleep(0.2)
            
            if not test_success:
                print(f"❌ Error: Cannot read frames from stream")
                cap.release()
                return None, None
            
            # Get properties
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            
            if width == 0 or height == 0:
                if test_frame is not None:
                    height, width = test_frame.shape[:2]
            
            print(f"  Resolution: {width}x{height}, FPS: {fps if fps > 0 else 'Unknown'}")
            return cap, None
        
        elif mjpeg_stream:
            # MJPEG stream - get first frame to determine resolution
            ret, test_frame = mjpeg_stream.read_frame()
            if ret and test_frame is not None:
                height, width = test_frame.shape[:2]
                print(f"  ✅ MJPEG stream connected")
                print(f"  Resolution: {width}x{height}")
                # Reset stream for actual reading
                mjpeg_stream.release()
                mjpeg_stream = self.connect_mjpeg(self.camera_source)
                return None, mjpeg_stream
            else:
                print(f"❌ Error: Cannot read frames from MJPEG stream")
                mjpeg_stream.release()
                return None, None
        
        return None, None
    
    def read_frame(self, cap, mjpeg_stream):
        """Read frame from either OpenCV VideoCapture or MJPEG stream"""
        if cap:
            with suppress_stderr():
                return cap.read()
        elif mjpeg_stream:
            return mjpeg_stream.read_frame()
        return False, None
    
    def process_frames(self, cap, mjpeg_stream):
        """Single-threaded frame processing loop"""
        frame_count = 0
        frame_skip_counter = 0
        last_stats_time = time.time()
        
        while self.running:
            # Read frame
            read_start = time.time()
            ret, frame = self.read_frame(cap, mjpeg_stream)
            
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
            
            # Run inference
            inference_start = time.time()
            try:
                detections = self.inferencer.infer_frame(frame)
                inference_time = (time.time() - inference_start) * 1000
                self.stats['inference_times'].append(inference_time)
            except Exception as e:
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
        print("Fast Multi-Protocol Camera Inference")
        print("=" * 60)
        print(f"Camera source: {self.camera_source}")
        print(f"Model: {self.engine_path}")
        print(f"Confidence threshold: {self.conf_threshold}")
        print(f"Output folder: {self.output_folder}/")
        print(f"Frame skipping: {self.skip_frames}")
        print(f"Connection type: {self.connection_type}")
        print("=" * 60)
        
        # Connect to camera
        cap, mjpeg_stream = self.connect_camera()
        
        if cap is None and mjpeg_stream is None:
            return False
        
        print(f"\nStarting inference...")
        print("Press Ctrl+C to stop\n")
        
        # Start processing
        self.running = True
        self.stats['start_time'] = time.time()
        
        try:
            self.process_frames(cap, mjpeg_stream)
        except KeyboardInterrupt:
            print("\n\n⚠️  Interrupted by user")
        finally:
            self.stop(cap, mjpeg_stream)
    
    def stop(self, cap, mjpeg_stream):
        """Stop inference and cleanup"""
        print("\n\nStopping inference...")
        self.running = False
        
        if cap:
            cap.release()
        if mjpeg_stream:
            mjpeg_stream.release()
        
        # Cleanup inference engine
        if hasattr(self, 'inferencer') and self.inferencer is not None:
            try:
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
                pass
        
        # Save results
        self.save_results()
        
        # Print final statistics
        self.print_final_stats()
    
    def save_results(self):
        """Save detection results to JSON"""
        if not self.stats['detections']:
            print("No detections found to save.")
            return
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        all_detections_file = os.path.join(self.output_folder, f"detections_{timestamp}.json")
        with open(all_detections_file, 'w') as f:
            json.dump(self.stats['detections'], f, indent=2)
        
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
            "connection_type": self.connection_type,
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
        print(f"Connection type: {self.connection_type}")
        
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
        description='Fast multi-protocol camera inference for fabric defect detection',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Connection Types:
  auto    - Auto-detect from URL (default)
  rtsp    - RTSP stream (rtsp://...)
  mjpeg   - HTTP MJPEG stream (http://.../mjpeg) - FASTEST for Seeed Studio cameras
  socket  - Socket connection (future support)

Examples:
  # Auto-detect (will try MJPEG first if HTTP URL)
  /usr/bin/python3.6 inference/camera_inference_multi.py --camera http://admin:admin@192.168.42.1/mjpeg --engine models/model.engine
  
  # Force RTSP
  /usr/bin/python3.6 inference/camera_inference_multi.py --camera rtsp://admin:admin@192.168.42.1:554/live --engine models/model.engine --type rtsp
  
  # Force MJPEG (fastest)
  /usr/bin/python3.6 inference/camera_inference_multi.py --camera http://admin:admin@192.168.42.1/mjpeg --engine models/model.engine --type mjpeg
  
  # USB camera
  /usr/bin/python3.6 inference/camera_inference_multi.py --camera 0 --engine models/model.engine
        """
    )
    
    parser.add_argument('--camera', type=str, required=True,
                       help='Camera source: USB index (0,1,2...), RTSP URL, or HTTP MJPEG URL')
    parser.add_argument('--engine', type=str, required=True,
                       help='Path to TensorRT engine file')
    parser.add_argument('--conf', type=float, default=0.3,
                       help='Confidence threshold (default: 0.3)')
    parser.add_argument('--output', type=str, default='detections_fast',
                       help='Output folder for results (default: detections_fast)')
    parser.add_argument('--skip', type=int, default=1,
                       help='Process every Nth frame (default: 1, process all frames)')
    parser.add_argument('--type', type=str, default='auto',
                       choices=['auto', 'rtsp', 'mjpeg', 'socket'],
                       help='Connection type: auto (detect), rtsp, mjpeg, or socket (default: auto)')
    
    args = parser.parse_args()
    
    if args.skip < 1:
        print("Error: --skip must be >= 1")
        sys.exit(1)
    
    inference = FastCameraInference(
        camera_source=args.camera,
        engine_path=args.engine,
        conf_threshold=args.conf,
        output_folder=args.output,
        skip_frames=args.skip,
        connection_type=args.type
    )
    
    success = inference.start()
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()

