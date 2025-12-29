#!/usr/bin/env python3
"""
Video Inference Script for Fabric Defect Detection
Process video files and save annotated results
"""

import cv2
import argparse
import sys
import os
import time
import numpy as np
from pathlib import Path
import json
from datetime import datetime

# Add parent directory to path
_script_dir = os.path.dirname(os.path.abspath(__file__))
_parent_dir = os.path.dirname(_script_dir)
sys.path.insert(0, _parent_dir)

try:
    from inference_engine import YOLOv8TensorRTInference, CLASS_NAMES
except ImportError as e:
    print(f"Error: inference_engine.py not found: {e}")
    sys.exit(1)


def process_video(video_path, engine_path, conf_threshold=0.3, output_path=None, 
                 save_json=False, show_progress=True):
    """
    Process a video file and save annotated output
    
    Args:
        video_path: Path to input video file
        engine_path: Path to TensorRT engine file
        conf_threshold: Confidence threshold
        output_path: Output video path (auto-generated if None)
        save_json: Save detection results to JSON
        show_progress: Show progress bar
    """
    if not os.path.exists(video_path):
        print(f"❌ Error: Video file not found: {video_path}")
        return False
    
    if not os.path.exists(engine_path):
        print(f"❌ Error: Engine file not found: {engine_path}")
        return False
    
    # Generate output path if not provided
    if output_path is None:
        video_name = Path(video_path).stem
        output_dir = Path(video_path).parent / "output"
        output_dir.mkdir(exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = str(output_dir / f"{video_name}_annotated_{timestamp}.mp4")
    
    print("=" * 60)
    print("Video Inference - Fabric Defect Detection")
    print("=" * 60)
    print(f"Input video: {video_path}")
    print(f"Model: {engine_path}")
    print(f"Confidence threshold: {conf_threshold}")
    print(f"Output video: {output_path}")
    print("=" * 60)
    
    # Initialize inference engine
    try:
        print("\nLoading inference engine...")
        inferencer = YOLOv8TensorRTInference(engine_path, conf_threshold)
        print("✅ Inference engine loaded!")
    except Exception as e:
        print(f"❌ Error loading inference engine: {e}")
        return False
    
    # Open video
    print(f"\nOpening video: {video_path}")
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"❌ Error: Could not open video file: {video_path}")
        return False
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video properties:")
    print(f"  Resolution: {width}x{height}")
    print(f"  FPS: {fps}")
    print(f"  Total frames: {total_frames}")
    
    # Setup video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    if not out.isOpened():
        print(f"❌ Error: Could not create output video: {output_path}")
        cap.release()
        return False
    
    # Processing statistics
    frame_count = 0
    detection_count = 0
    inference_times = []
    all_detections = []
    start_time = time.time()
    
    print(f"\nProcessing video...")
    print("=" * 60)
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Run inference
            inference_start = time.time()
            try:
                detections = inferencer.infer_frame(frame)
                inference_time = (time.time() - inference_start) * 1000
                inference_times.append(inference_time)
            except Exception as e:
                print(f"⚠️  Inference error on frame {frame_count}: {e}")
                detections = []
                inference_time = 0
            
            # Draw detections
            if len(detections) > 0:
                detection_count += 1
                annotated_frame = inferencer.draw_detections(frame, detections)
                
                # Save detection data if requested
                if save_json:
                    frame_detections = {
                        "frame_number": frame_count,
                        "timestamp": frame_count / fps,  # seconds
                        "num_detections": len(detections),
                        "inference_time_ms": inference_time,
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
                    
                    all_detections.append(frame_detections)
            else:
                annotated_frame = frame.copy()
            
            # Write frame
            out.write(annotated_frame)
            
            # Show progress
            if show_progress and frame_count % 30 == 0:
                elapsed = time.time() - start_time
                progress = (frame_count / total_frames * 100) if total_frames > 0 else 0
                avg_inference = np.mean(inference_times[-30:]) if inference_times else 0
                eta = (total_frames - frame_count) * (elapsed / frame_count) if frame_count > 0 else 0
                print(f"Progress: {progress:.1f}% | Frame {frame_count}/{total_frames} | "
                      f"Inference: {avg_inference:.1f}ms | Detections: {detection_count} | "
                      f"ETA: {eta:.1f}s")
    
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user")
    finally:
        cap.release()
        out.release()
        
        # Save JSON if requested
        if save_json and all_detections:
            json_path = output_path.replace('.mp4', '_detections.json')
            with open(json_path, 'w') as f:
                json.dump(all_detections, f, indent=2)
            print(f"\n💾 Detection results saved to: {json_path}")
        
        # Print statistics
        elapsed = time.time() - start_time
        overall_fps = frame_count / elapsed if elapsed > 0 else 0
        detection_fps = detection_count / elapsed if elapsed > 0 else 0
        
        print(f"\n" + "=" * 60)
        print("Processing Complete!")
        print("=" * 60)
        print(f"Total frames: {frame_count}")
        print(f"Frames with detections: {detection_count}")
        print(f"Duration: {elapsed:.2f} seconds")
        print(f"Overall FPS: {overall_fps:.2f}")
        print(f"Detection FPS: {detection_fps:.2f}")
        if inference_times:
            print(f"Inference time: avg={np.mean(inference_times):.2f}ms, "
                  f"min={np.min(inference_times):.2f}ms, max={np.max(inference_times):.2f}ms")
        print(f"Output video: {output_path}")
        print("=" * 60)
    
    return True


def main():
    parser = argparse.ArgumentParser(description='Video inference for fabric defect detection')
    parser.add_argument('--video', type=str, required=True, help='Path to input video file')
    parser.add_argument('--engine', type=str, required=True, help='Path to TensorRT engine file')
    parser.add_argument('--conf', type=float, default=0.3, help='Confidence threshold (default: 0.3)')
    parser.add_argument('--output', type=str, default=None, help='Output video path (auto-generated if not specified)')
    parser.add_argument('--json', action='store_true', help='Save detection results to JSON file')
    parser.add_argument('--no-progress', action='store_true', help='Hide progress output')
    
    args = parser.parse_args()
    
    success = process_video(
        args.video,
        args.engine,
        args.conf,
        args.output,
        args.json,
        not args.no_progress
    )
    
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()

