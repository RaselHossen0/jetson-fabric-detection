#!/usr/bin/env python3
"""
Batch Inference Script for Fabric Defect Detection
Process all images in a folder and save results
"""

import cv2
import argparse
import os
import sys
import time
from pathlib import Path
import json
from datetime import datetime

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
    exit(1)

try:
    from inference_engine import YOLOv8TensorRTInference, CLASS_NAMES
except ImportError as e:
    error_msg = str(e)
    if 'tensorrt' in error_msg.lower() or 'pycuda' in error_msg.lower():
        print(f"Error: Missing required dependencies")
        print(f"  {error_msg}")
        print(f"\nPlease install TensorRT and PyCUDA on Jetson")
    else:
        print(f"Error importing inference_engine.py: {error_msg}")
    exit(1)


def process_batch(input_folder, engine_path, output_folder="batch_results", conf_threshold=0.5, 
                 save_annotated=True, save_json=True):
    """
    Process all images in a folder
    
    Args:
        input_folder: Folder containing images to process
        engine_path: Path to TensorRT engine file
        output_folder: Folder to save results
        conf_threshold: Confidence threshold
        save_annotated: Save annotated images
        save_json: Save results as JSON
    """
    print("=" * 60)
    print("Batch Fabric Defect Detection")
    print("=" * 60)
    print(f"Input folder: {input_folder}")
    print(f"Model: {engine_path}")
    print(f"Output folder: {output_folder}")
    print(f"Confidence threshold: {conf_threshold}")
    print("=" * 60)
    
    # Create output folders
    os.makedirs(output_folder, exist_ok=True)
    if save_annotated:
        annotated_folder = os.path.join(output_folder, "annotated")
        os.makedirs(annotated_folder, exist_ok=True)
    
    # Load model
    print("\nLoading inference engine...")
    try:
        inferencer = YOLOv8TensorRTInference(engine_path, conf_threshold)
        print("✅ Inference engine loaded!")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return
    
    # Find all images
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    image_files = []
    for ext in image_extensions:
        image_files.extend(Path(input_folder).glob(f'*{ext}'))
        image_files.extend(Path(input_folder).glob(f'*{ext.upper()}'))
    
    if not image_files:
        print(f"❌ No images found in {input_folder}")
        return
    
    print(f"\nFound {len(image_files)} images to process")
    print("=" * 60)
    
    # Process images
    results = []
    total_detections = 0
    images_with_defects = 0
    start_time = time.time()
    
    for i, img_path in enumerate(image_files, 1):
        print(f"\n[{i}/{len(image_files)}] Processing: {img_path.name}")
        
        try:
            # Run inference
            inference_start = time.time()
            detections = inferencer.infer(str(img_path))
            inference_time = (time.time() - inference_start) * 1000
            
            # Process results
            result = {
                'image': str(img_path.name),
                'path': str(img_path),
                'num_defects': len(detections),
                'has_defects': len(detections) > 0,
                'inference_time_ms': inference_time,
                'detections': []
            }
            
            if len(detections) > 0:
                images_with_defects += 1
                total_detections += len(detections)
                
                # Draw detections
                image = cv2.imread(str(img_path))
                annotated = inferencer.draw_detections(image, detections)
                
                # Save annotated image
                if save_annotated:
                    output_path = os.path.join(annotated_folder, f"annotated_{img_path.name}")
                    cv2.imwrite(output_path, annotated)
                    result['annotated_path'] = output_path
                
                # Extract detection details
                for det in detections:
                    x1, y1, x2, y2, conf, class_id = det
                    class_name = CLASS_NAMES[int(class_id)] if int(class_id) < len(CLASS_NAMES) else f"Class {int(class_id)}"
                    
                    result['detections'].append({
                        'class_id': int(class_id),
                        'class_name': class_name,
                        'confidence': float(conf),
                        'bbox': [int(x1), int(y1), int(x2), int(y2)]
                    })
                
                print(f"  ✅ Found {len(detections)} defect(s): {', '.join([d['class_name'] for d in result['detections']])}")
            else:
                print(f"  ✅ No defects detected")
            
            results.append(result)
            
        except Exception as e:
            print(f"  ❌ Error processing {img_path.name}: {e}")
            results.append({
                'image': str(img_path.name),
                'path': str(img_path),
                'error': str(e)
            })
    
    # Save JSON results
    if save_json:
        json_path = os.path.join(output_folder, f"results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        with open(json_path, 'w') as f:
            json.dump({
                'summary': {
                    'total_images': len(image_files),
                    'images_with_defects': images_with_defects,
                    'images_without_defects': len(image_files) - images_with_defects,
                    'total_defects': total_detections,
                    'defect_rate': (images_with_defects / len(image_files)) * 100 if image_files else 0,
                    'average_inference_time_ms': sum(r.get('inference_time_ms', 0) for r in results) / len(results) if results else 0,
                    'total_time_seconds': time.time() - start_time
                },
                'results': results
            }, f, indent=2)
        print(f"\n💾 Results saved to: {json_path}")
    
    # Print summary
    elapsed = time.time() - start_time
    print("\n" + "=" * 60)
    print("BATCH PROCESSING SUMMARY")
    print("=" * 60)
    print(f"Total images processed: {len(image_files)}")
    print(f"Images with defects: {images_with_defects}")
    print(f"Images without defects: {len(image_files) - images_with_defects}")
    print(f"Total defects found: {total_detections}")
    print(f"Defect rate: {(images_with_defects / len(image_files)) * 100:.1f}%")
    print(f"Total time: {elapsed:.2f} seconds")
    print(f"Average time per image: {elapsed / len(image_files):.2f} seconds")
    print(f"Average FPS: {len(image_files) / elapsed:.2f}")
    if save_annotated:
        print(f"\n📁 Annotated images saved to: {annotated_folder}/")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description='Batch process images for fabric defect detection')
    parser.add_argument('--input', type=str, required=True,
                       help='Input folder containing images')
    parser.add_argument('--engine', type=str, required=True,
                       help='Path to TensorRT engine file')
    parser.add_argument('--output', type=str, default='batch_results',
                       help='Output folder for results (default: batch_results)')
    parser.add_argument('--conf', type=float, default=0.5,
                       help='Confidence threshold (default: 0.5)')
    parser.add_argument('--no-annotated', action='store_true',
                       help='Do not save annotated images')
    parser.add_argument('--no-json', action='store_true',
                       help='Do not save JSON results')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        print(f"Error: Input folder not found: {args.input}")
        return
    
    if not os.path.exists(args.engine):
        print(f"Error: Engine file not found: {args.engine}")
        return
    
    process_batch(
        args.input,
        args.engine,
        args.output,
        args.conf,
        save_annotated=not args.no_annotated,
        save_json=not args.no_json
    )


if __name__ == '__main__':
    main()

