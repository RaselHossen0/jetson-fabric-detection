#!/usr/bin/env python3
"""
Post-process detection results from fast inference
Reads JSON files and draws annotations on saved frames
"""

import cv2
import json
import argparse
import os
from pathlib import Path
import sys

# Add parent directory to path
_script_dir = os.path.dirname(os.path.abspath(__file__))
_parent_dir = os.path.dirname(_script_dir)
sys.path.insert(0, _parent_dir)

try:
    from trt_utils import draw_detections, CLASS_NAMES
except ImportError:
    # Fallback to simple drawing
    CLASS_NAMES = [
        "Fly Yarn", "Needle Broken", "Set off", "Hole",
        "Objects", "Oil Spot", "Thread Error"
    ]
    
    def draw_detections(img, detections):
        """Simple drawing function"""
        out = img.copy()
        for det in detections:
            if len(det) == 6:
                x1, y1, x2, y2, conf, cls = det
            else:
                # Assume dict format
                x1, y1, x2, y2 = det['bbox']
                conf = det['confidence']
                cls = det['class_id']
            
            cls = int(cls)
            name = CLASS_NAMES[cls] if 0 <= cls < len(CLASS_NAMES) else f"cls_{cls}"
            color = (0, 0, 255)
            
            cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            label = f"{name}: {conf:.2f}"
            
            (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(out, (int(x1), int(y1) - th - bl - 4), (int(x1) + tw, int(y1)), color, -1)
            cv2.putText(out, label, (int(x1), int(y1) - bl - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        return out


def process_detection_file(json_file, frames_folder, output_folder):
    """Process a single JSON detection file"""
    print(f"\nProcessing: {json_file}")
    
    with open(json_file, 'r') as f:
        detections = json.load(f)
    
    if not isinstance(detections, list):
        detections = [detections]
    
    processed = 0
    for detection_data in detections:
        frame_file = detection_data.get('frame_file', '')
        frame_path = os.path.join(frames_folder, frame_file)
        
        if not os.path.exists(frame_path):
            print(f"  ⚠️  Frame not found: {frame_file}")
            continue
        
        # Load frame
        frame = cv2.imread(frame_path)
        if frame is None:
            print(f"  ⚠️  Could not load frame: {frame_file}")
            continue
        
        # Convert detections to format for drawing
        dets = []
        for det in detection_data.get('detections', []):
            bbox = det['bbox']
            dets.append([bbox[0], bbox[1], bbox[2], bbox[3], det['confidence'], det['class_id']])
        
        # Draw detections
        annotated = draw_detections(frame, dets)
        
        # Save annotated image
        output_filename = f"annotated_{detection_data.get('frame_number', 0):06d}.jpg"
        output_path = os.path.join(output_folder, output_filename)
        cv2.imwrite(output_path, annotated, [cv2.IMWRITE_JPEG_QUALITY, 95])
        
        processed += 1
    
    print(f"  ✅ Processed {processed} frames")
    return processed


def main():
    parser = argparse.ArgumentParser(description='Post-process detection results')
    parser.add_argument('--input', type=str, required=True,
                       help='Input folder containing detections JSON and frames/')
    parser.add_argument('--output', type=str, default=None,
                       help='Output folder for annotated images (default: input/annotated)')
    parser.add_argument('--json', type=str, default=None,
                       help='Process specific JSON file (optional)')
    
    args = parser.parse_args()
    
    input_folder = args.input
    frames_folder = os.path.join(input_folder, "frames")
    output_folder = args.output or os.path.join(input_folder, "annotated")
    
    os.makedirs(output_folder, exist_ok=True)
    
    print("=" * 60)
    print("Post-processing Detection Results")
    print("=" * 60)
    print(f"Input folder: {input_folder}")
    print(f"Frames folder: {frames_folder}")
    print(f"Output folder: {output_folder}")
    print("=" * 60)
    
    if not os.path.exists(frames_folder):
        print(f"❌ Error: Frames folder not found: {frames_folder}")
        return 1
    
    # Find JSON files
    if args.json:
        json_files = [args.json] if os.path.exists(args.json) else []
    else:
        json_files = list(Path(input_folder).glob("detections_*.json"))
    
    if not json_files:
        print(f"❌ Error: No detection JSON files found in {input_folder}")
        return 1
    
    print(f"\nFound {len(json_files)} JSON file(s)")
    
    total_processed = 0
    for json_file in sorted(json_files):
        processed = process_detection_file(str(json_file), frames_folder, output_folder)
        total_processed += processed
    
    print(f"\n" + "=" * 60)
    print(f"✅ Post-processing complete!")
    print(f"  Processed {total_processed} frames")
    print(f"  Annotated images saved to: {output_folder}/")
    print("=" * 60)
    
    return 0


if __name__ == '__main__':
    sys.exit(main())

