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


def process_rtsp_stream(rtsp_url, engine_path, conf_threshold=0.5, show_stream=None, save_detections=False, output_folder="detected_frames", skip_frames=1):
    """
    Process RTSP stream with fabric defect detection
    
    Args:
        rtsp_url: RTSP stream URL
        engine_path: Path to TensorRT engine file
        conf_threshold: Confidence threshold for detections
        show_stream: Whether to display the stream (None = auto-detect)
        save_detections: Whether to save frames with detections
        output_folder: Folder to save detected frames (default: "detected_frames")
        skip_frames: Process every Nth frame (1=all frames, 2=every other, etc.) for faster FPS
    """
    # Setup error logging first
    error_logger = setup_error_logging("camera_errors.log")
    
    # Auto-detect display if not specified
    if show_stream is None:
        show_stream = has_display()
    elif show_stream:
        # Even if explicitly requested, verify display is actually available
        if not has_display():
            print("⚠️  Warning: Display requested but not available. Running in headless mode.")
            print("   Set DISPLAY environment variable or run on a machine with X11 display.")
            show_stream = False
    
    # Create output folder for detected frames
    if save_detections:
        os.makedirs(output_folder, exist_ok=True)
        print(f"📁 Detected frames will be saved to: {output_folder}/")
    
    print("=" * 60)
    print("Real-time Fabric Defect Detection - RTSP Stream")
    print("=" * 60)
    print(f"RTSP URL: {rtsp_url}")
    print(f"Model: {engine_path}")
    print(f"Confidence threshold: {conf_threshold}")
    print(f"Display mode: {'✅ Enabled (video will show on monitor)' if show_stream else 'Headless (no display)'}")
    if save_detections:
        print(f"💾 Saving detected frames to: {output_folder}/")
    if skip_frames > 1:
        print(f"⚡ Frame skipping: Processing every {skip_frames} frame(s) for faster FPS")
    if show_stream:
        print("Controls: Press 'q/z/x' to quit, 's' to save frame, 'i' for info")
        print("Window is resizable - drag corners to adjust size")
    print("=" * 60)
    
    # Initialize inference engine
    inferencer = None
    try:
        print("\nLoading inference engine...")
        inferencer = YOLOv8TensorRTInference(engine_path, conf_threshold)
        print("✅ Inference engine loaded!")
    except Exception as e:
        print(f"❌ Error loading inference engine: {e}")
        return False
    
    # Check camera connectivity first
    print(f"\nChecking camera connectivity...")
    if not check_camera_connectivity(rtsp_url):
        print("⚠️  Warning: Cannot reach camera on port 554")
        print("   Camera may be offline or on different network")
        print("   Continuing anyway...")
    else:
        print("✅ Camera is reachable")
    
    # Open RTSP stream with GStreamer pipeline (best for Jetson hardware decoding)
    print(f"\nConnecting to RTSP stream...")
    
    cap = None
    
    # Try GStreamer pipeline first (recommended for Jetson - uses hardware decoder)
    if hasattr(cv2, 'CAP_GSTREAMER'):
        print("  Trying GStreamer with hardware decoding...")
        try:
            # Build GStreamer pipeline for Jetson hardware acceleration
            gst_pipeline = (
                f'rtspsrc location="{rtsp_url}" protocols=tcp latency=100 '
                f'drop-on-latency=true ! '
                f'queue max-size-buffers=2 leaky=downstream ! '
                f'rtph264depay ! h264parse ! omxh264dec ! '
                f'nvvidconv ! video/x-raw,format=BGRx ! '
                f'videoconvert ! video/x-raw,format=BGR ! '
                f'appsink drop=true max-buffers=2'
            )
            print(f"  Pipeline: {gst_pipeline[:80]}...")
            cap = cv2.VideoCapture(gst_pipeline, cv2.CAP_GSTREAMER)
            
            if cap.isOpened():
                print(f"✅ Connected using GStreamer (hardware accelerated)")
            else:
                if cap:
                    cap.release()
                cap = None
                print("  GStreamer hardware pipeline failed, trying FFMPEG...")
        except Exception as e:
            if cap:
                cap.release()
            cap = None
            print(f"  GStreamer failed: {e}")
    
    # Fallback to FFMPEG if GStreamer failed
    if cap is None or not cap.isOpened():
        print("  Trying FFMPEG backend...")
        rtsp_options = "?rtsp_transport=tcp&timeout=5000000"
        
        # Check if URL already has parameters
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
                print(f"✅ Connected using FFMPEG")
            else:
                # Try without options
                cap = cv2.VideoCapture(rtsp_url)
                if cap.isOpened():
                    print(f"✅ Connected using default backend")
        except Exception as e:
            print(f"  FFMPEG failed: {e}")
    
    # Set buffer size to reduce latency and improve FPS
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Small buffer = lower latency
        # Try to set FPS (may not work for all cameras)
        cap.set(cv2.CAP_PROP_FPS, 15)
    except:
        pass  # Some backends don't support this
    
    # Verify connection
    if not cap.isOpened():
        error_msg = f"Could not open RTSP stream: {rtsp_url}"
        error_logger.error(error_msg)
        error_logger.error("Troubleshooting: Check camera power, verify RTSP URL, test network connectivity")
        print(f"\n❌ Error: {error_msg}")
        print("\nTroubleshooting:")
        print("1. Check camera is powered and connected")
        print("2. Verify RTSP URL is correct")
        print("3. Test connection: ping 192.168.42.1")
        print("4. Try: python3 check_rtsp_stream.py --url <URL>")
        print(f"5. Error logged to: camera_errors.log")
        print("\nExiting...")
        return False
    
    # Verify we can actually read frames (with timeout to avoid hanging)
    print("  Verifying connection by reading a test frame...")
    print("  (This may take a few seconds for the stream to initialize...)")
    test_success = False
    test_frame = None
    for attempt in range(15):  # Try up to 15 times (3 seconds total)
        try:
            ret, frame = cap.read()
            if ret and frame is not None and frame.size > 0:
                test_success = True
                test_frame = frame
                print(f"  ✅ Successfully read test frame (attempt {attempt + 1})")
                break
            else:
                print(f"  Attempt {attempt + 1}/15... (waiting for stream)")
        except Exception as e:
            print(f"  Attempt {attempt + 1}/15 error: {e}")
        time.sleep(0.2)  # Wait 200ms between attempts
    
    if not test_success:
        error_msg = f"Cannot read frames from RTSP stream after 10 attempts. Stream may be unavailable."
        error_logger.error(error_msg)
        print(f"\n❌ Error: {error_msg}")
        print("The connection opened but frames cannot be read.")
        print("Possible issues:")
        print("  1. RTSP URL may be incorrect")
        print("  2. Camera may require different authentication")
        print("  3. Network connectivity issues")
        print("  4. Camera may not be streaming")
        print("\nExiting...")
        cap.release()
        return False
    
    print("✅ RTSP stream connected and verified!")
    
    # Get stream properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    # If resolution is 0x0, get it from the test frame
    if width == 0 or height == 0:
        if test_frame is not None:
            height, width = test_frame.shape[:2]
            print(f"  Note: Got resolution from test frame")
    
    print(f"Stream resolution: {width}x{height}, FPS: {fps}")
    
    # Setup display window if needed (must be done before resizing)
    window_name = None
    if show_stream:
        try:
            window_name = 'Fabric Defect Detection - RTSP Stream'
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)  # Make window resizable
            print("✅ Display window created (press 'q' to quit, 's' to save frame)")
            
            # Set display window size based on stream resolution
            # Scale down if too large for display
            max_display_width = 1920
            if width > max_display_width:
                scale = max_display_width / width
                display_width = int(width * scale)
                display_height = int(height * scale)
            else:
                display_width = width
                display_height = height
            cv2.resizeWindow(window_name, display_width, display_height)
            print(f"Display window size: {display_width}x{display_height}")
        except Exception as e:
            print(f"⚠️  Warning: Could not create display window: {e}")
            print("   Falling back to headless mode (detections will still be saved)")
            show_stream = False
            window_name = None
    print()
    
    frame_count = 0
    detection_count = 0
    start_time = time.time()
    inference_times = []
    frame_read_times = []
    detection_times = []
    last_detection_time = time.time()
    last_frame_time = time.time()
    
    # Stream is already verified, just confirm it's stable
    print("Confirming stream stability...")
    stable_frames = 0
    max_wait = 10  # Reduced since we already verified
    wait_count = 0
    
    while wait_count < max_wait:
        ret, frame = cap.read()
        if ret and frame is not None:
            stable_frames += 1
            if stable_frames >= 2:  # Got 2 good frames
                print("✅ Stream is stable!")
                break
        else:
            wait_count += 1
            if wait_count % 5 == 0:
                print(f"  Waiting... ({wait_count}/{max_wait})")
            time.sleep(0.1)
    
    if wait_count >= max_wait:
        print("⚠️  Warning: Stream had issues during stabilization, but continuing...")
    
    try:
        consecutive_failures = 0
        max_consecutive_failures = 500  # Very high tolerance for unstable streams
        total_failures = 0
        frame_skip_counter = 0
        last_success_time = time.time()
        
        while True:
            # Read frame (H.264 warnings are non-fatal)
            ret, frame = cap.read()
            
            if not ret or frame is None:
                consecutive_failures += 1
                total_failures += 1
                time_since_success = time.time() - last_success_time
                
                # Exit early if we never got a successful frame and it's been too long
                if frame_count == 0 and consecutive_failures > 200 and time_since_success > 5:
                    error_msg = f"Never received any frames. {consecutive_failures} consecutive failures after {time_since_success:.1f}s. Stream appears unavailable."
                    error_logger.error(error_msg)
                    print(f"\n❌ {error_msg}")
                    print("The RTSP connection opened but no frames can be read.")
                    print("Please check:")
                    print("  1. RTSP URL is correct: " + rtsp_url)
                    print("  2. Camera is streaming")
                    print("  3. Network connectivity")
                    print("  4. Camera authentication credentials")
                    print("\nExiting...")
                    cap.release()
                    return False
                
                # Log error to file
                if consecutive_failures == 1 or consecutive_failures % 100 == 0:
                    error_logger.error(f"Frame read failure: consecutive={consecutive_failures}, total={total_failures}, time_since_success={time_since_success:.2f}s")
                
                # Fast skip on failures - don't wait long
                if consecutive_failures < 10:
                    # Quick retry for first few failures
                    time.sleep(0.001)  # Very short wait
                elif consecutive_failures < 50:
                    # Slightly longer wait for persistent failures
                    time.sleep(0.003)
                else:
                    # Longer wait only for many failures
                    time.sleep(0.01)
                
                # Only reconnect if we haven't had success in a long time
                should_reconnect = (consecutive_failures > max_consecutive_failures and 
                                  time_since_success > 30)  # No success for 30 seconds
                
                if should_reconnect:
                    error_msg = f"Too many failures ({consecutive_failures}) and no success for {time_since_success:.1f}s. Total failures: {total_failures}"
                    error_logger.error(error_msg)
                    print(f"\n❌ {error_msg}")
                    print("Attempting to reconnect...")
                    # Try to reconnect
                    cap.release()
                    time.sleep(2)
                    cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
                    try:
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    except Exception as e:
                        error_logger.error(f"Failed to set buffer size during reconnect: {e}")
                    consecutive_failures = 0
                    # Wait for stream to stabilize again
                    print("Waiting for stream to stabilize...")
                    for _ in range(10):
                        ret, _ = cap.read()
                        if ret:
                            break
                        time.sleep(0.1)
                    continue
                elif consecutive_failures % 200 == 0:  # Less frequent warnings
                    print(f"⚠️  Frame read issues ({consecutive_failures} consecutive, {total_failures} total, {time_since_success:.1f}s since last success)...")
                continue
            
            # Success - reset counters
            consecutive_failures = 0
            last_success_time = time.time()
            
            # Measure frame read time
            current_time = time.time()
            frame_read_time = (current_time - last_frame_time) * 1000  # ms
            frame_read_times.append(frame_read_time)
            last_frame_time = current_time
            
            # Optional: Skip frames for faster processing (if needed)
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
                
                # Debug: Print class IDs for first few detections
                if len(detections) > 0 and frame_count <= 5:
                    print(f"  Debug - Detections on frame {frame_count}:")
                    for i, det in enumerate(detections):
                        x1, y1, x2, y2, conf, class_id = det
                        class_id = int(class_id)
                        class_name = CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else f"Class {class_id}"
                        print(f"    Detection {i+1}: Class ID={class_id}, Name={class_name}, Conf={conf:.3f}")
            except Exception as e:
                error_logger.error(f"Inference error on frame {frame_count}: {e}")
                if frame_count % 30 == 0:  # Only print errors occasionally
                    print(f"⚠️  Inference error: {e}")
                detections = []
                inference_time = 0
            
            # Draw detections
            if len(detections) > 0:
                detection_count += 1
                detection_times.append(time.time() - last_detection_time)
                last_detection_time = time.time()
                annotated_frame = inferencer.draw_detections(frame, detections)
                
                # Debug: Print class distribution
                class_counts = {}
                for det in detections:
                    x1, y1, x2, y2, conf, class_id = det
                    class_id = int(class_id)
                    class_name = CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else f"Class {class_id}"
                    class_counts[class_name] = class_counts.get(class_name, 0) + 1
                
                # Save frame with detections if requested
                if save_detections:
                    # Create filename with timestamp and frame number
                    timestamp = time.strftime("%Y%m%d_%H%M%S")
                    # Include class names in filename
                    classes_str = "_".join([f"{k}{v}" for k, v in class_counts.items()])
                    filename = f"{output_folder}/detection_{timestamp}_frame{frame_count:06d}_{len(detections)}defects_{classes_str}.jpg"
                    # Save with high quality
                    cv2.imwrite(filename, annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    if detection_count % 10 == 1 or detection_count <= 5:  # Print first few and every 10th
                        print(f"💾 Saved: {filename}")
                        print(f"   Classes detected: {', '.join([f'{k}({v})' for k, v in class_counts.items()])}")
            else:
                annotated_frame = frame.copy()
            
            # Add info overlay
            elapsed = time.time() - start_time
            avg_fps = frame_count / elapsed if elapsed > 0 else 0
            avg_inference = np.mean(inference_times[-30:]) if inference_times else 0
            
            info_lines = [
                f"Frames: {frame_count} | FPS: {avg_fps:.1f}",
                f"Inference: {avg_inference:.1f}ms | Detections: {len(detections)}",
                f"Total defects found: {detection_count}"
            ]
            
            # Add class info if detections found
            if len(detections) > 0:
                class_info = {}
                for det in detections:
                    x1, y1, x2, y2, conf, class_id = det
                    class_id = int(class_id)
                    class_name = CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else f"Class{class_id}"
                    if class_name not in class_info:
                        class_info[class_name] = 0
                    class_info[class_name] += 1
                classes_str = ", ".join([f"{k}:{v}" for k, v in class_info.items()])
                info_lines.append(f"Classes: {classes_str}")
            
            y_offset = 25
            for i, line in enumerate(info_lines):
                cv2.putText(annotated_frame, line, (10, y_offset + i * 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Display frame
            if show_stream and window_name:
                try:
                    cv2.imshow(window_name, annotated_frame)
                except Exception as e:
                    # If display fails during runtime, disable it
                    print(f"\n⚠️  Display error during runtime: {e}")
                    print("   Continuing in headless mode...")
                    show_stream = False
                    try:
                        cv2.destroyAllWindows()
                    except:
                        pass
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == ord('z') or key == ord('x'):
                print(f"\nStream stopped by user (pressed '{chr(key)}')")
                break
            elif key == ord('s'):
                filename = f"frame_{int(time.time())}.jpg"
                cv2.imwrite(filename, annotated_frame)
                print(f"✅ Frame saved: {filename}")
            elif key == ord('i'):
                print(f"\nFrame Info:")
                print(f"  Resolution: {width}x{height}")
                print(f"  Total frames: {frame_count}")
                print(f"  Frames with detections: {detection_count}")
                print(f"  Average inference time: {avg_inference:.2f} ms")
                print(f"  Average FPS: {avg_fps:.2f}")
            
    except KeyboardInterrupt:
        print("\n\nStream interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Cleanup
        try:
            cap.release()
        except:
            pass
        
        if show_stream:
            try:
                cv2.destroyAllWindows()
            except:
                pass
        
        # Cleanup inference engine - CRITICAL to prevent CUDA context errors
        if inferencer is not None:
            try:
                # Cleanup CUDA resources
                if hasattr(inferencer, 'stream') and inferencer.stream:
                    try:
                        inferencer.stream.free()
                    except:
                        pass
                if hasattr(inferencer, 'context') and inferencer.context:
                    try:
                        inferencer.context = None
                    except:
                        pass
                if hasattr(inferencer, 'engine') and inferencer.engine:
                    try:
                        inferencer.engine = None
                    except:
                        pass
                del inferencer
            except Exception as e:
                print(f"Warning during cleanup: {e}")
        
        # Force CUDA context cleanup to prevent PyCUDA errors
        try:
            import pycuda.driver as cuda
            import pycuda.autoinit
            
            # Detach from context to prevent double-cleanup by pycuda.autoinit
            # This prevents "cannot pop non-current context" error on exit
            try:
                current_context = cuda.Context.get_current()
                if current_context is not None:
                    # Synchronize to ensure all GPU operations are complete
                    cuda.Context.synchronize()
                    # Detach instead of pop - this prevents autoinit from trying to pop again
                    current_context.detach()
                    # Clear the autoinit context reference to prevent cleanup
                    if hasattr(pycuda.autoinit, 'context'):
                        pycuda.autoinit.context = None
            except cuda.LogicError:
                # Context already detached or invalid, that's fine
                pass
            except Exception as e:
                # Ignore cleanup errors - context may already be cleaned up
                pass
        except ImportError:
            # PyCUDA not available, skip cleanup
            pass
        except Exception as e:
            # Ignore all cleanup errors - PyCUDA cleanup is best-effort
            pass
        
        elapsed = time.time() - start_time
        overall_fps = frame_count / elapsed if elapsed > 0 else 0
        detection_fps = detection_count / elapsed if elapsed > 0 else 0
        
        print(f"\n" + "=" * 60)
        print(f"Stream Statistics:")
        print(f"=" * 60)
        print(f"  Total frames processed: {frame_count}")
        print(f"  Frames with detections: {detection_count}")
        print(f"  Duration: {elapsed:.2f} seconds")
        print(f"\nPerformance Metrics:")
        print(f"  Overall FPS: {overall_fps:.2f}")
        print(f"  Detection FPS: {detection_fps:.2f}")
        if inference_times:
            avg_inference = np.mean(inference_times)
            min_inference = np.min(inference_times)
            max_inference = np.max(inference_times)
            print(f"  Inference time: avg={avg_inference:.2f}ms, min={min_inference:.2f}ms, max={max_inference:.2f}ms")
            theoretical_max_fps = 1000.0 / avg_inference if avg_inference > 0 else 0
            print(f"  Theoretical max FPS: {theoretical_max_fps:.1f}")
        if frame_read_times:
            avg_read = np.mean(frame_read_times)
            print(f"  Frame read time: avg={avg_read:.2f}ms")
        if detection_times and len(detection_times) > 1:
            avg_detection_interval = np.mean(detection_times[1:])  # Skip first
            print(f"  Average time between detections: {avg_detection_interval:.2f}s")
        print(f"  Total frame read failures: {total_failures}")
        if save_detections and detection_count > 0:
            print(f"\n  💾 Saved {detection_count} detected frames to: {output_folder}/")
        print(f"\n  Error log saved to: camera_errors.log")
        print("=" * 60)
    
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

