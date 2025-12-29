#!/usr/bin/env python3
"""
Quick script to run fabric defect detection on Seeed Studio camera
Pre-configured with camera RTSP URL
"""

import sys
import os

# Add parent directory to path to import modules
_script_dir = os.path.dirname(os.path.abspath(__file__))
_parent_dir = os.path.dirname(_script_dir)
# Also add current working directory as fallback
_cwd = os.getcwd()

# Add both paths if not already present
for path in [_parent_dir, _cwd]:
    if path not in sys.path:
        sys.path.insert(0, path)

# Camera RTSP URL (pre-configured)
RTSP_URL = "rtsp://admin:admin@192.168.42.1:554/live"

# Default model path (relative to models directory)
DEFAULT_ENGINE = "models/model.engine"

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Fabric defect detection on Seeed Studio camera')
    parser.add_argument('--engine', type=str, default=DEFAULT_ENGINE,
                       help=f'Path to TensorRT engine file (default: {DEFAULT_ENGINE})')
    parser.add_argument('--conf', type=float, default=0.5,
                       help='Confidence threshold (default: 0.5)')
    parser.add_argument('--no-display', action='store_true',
                       help='Do not display video (headless mode)')
    parser.add_argument('--display', action='store_true',
                       help='Force display video on monitor (default: auto-detect)')
    parser.add_argument('--save', action='store_true',
                       help='Save frames with detections to folder')
    parser.add_argument('--output', type=str, default='detected_frames',
                       help='Output folder for detected frames (default: detected_frames)')
    parser.add_argument('--skip', type=int, default=1,
                       help='Process every Nth frame for faster FPS (1=all, 2=every other, 3=every third, etc.)')
    parser.add_argument('--test-stream', action='store_true',
                       help='Just test RTSP stream connection (no inference)')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("Fabric Defect Detection - Seeed Studio Camera")
    print("=" * 60)
    print(f"RTSP URL: {RTSP_URL}")
    print(f"Model: {args.engine}")
    print(f"Confidence: {args.conf}")
    print("=" * 60)
    
    if args.test_stream:
        # Just test the stream
        from check_rtsp_stream import check_rtsp_stream
        check_rtsp_stream(RTSP_URL, show_stream=not args.no_display)
    else:
        # Run inference
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'inference'))
        from rtsp_inference import process_rtsp_stream
        # Auto-detect display unless explicitly set
        if args.no_display:
            show_stream = False
        elif args.display:
            show_stream = True
        else:
            show_stream = None  # Auto-detect
        
        process_rtsp_stream(
            RTSP_URL,
            args.engine,
            args.conf,
            show_stream=show_stream,
            save_detections=args.save,
            output_folder=args.output,
            skip_frames=args.skip
        )

if __name__ == '__main__':
    main()

