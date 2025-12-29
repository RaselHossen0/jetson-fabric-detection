#!/usr/bin/env python3
"""
Debug script to analyze TensorRT output and understand why it always detects "Hole"
Run this on a single image to see the raw output
"""

import sys
import os
import numpy as np
import cv2

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference_engine import YOLOv8TensorRTInference

def analyze_output(image_path, engine_path):
    """Analyze the raw output from TensorRT"""
    print("=" * 60)
    print("TensorRT Output Analysis")
    print("=" * 60)
    
    inferencer = YOLOv8TensorRTInference(engine_path, conf_threshold=0.3)
    
    # Preprocess
    input_data, original_img, scale, orig_size = inferencer.preprocess_image(image_path)
    
    # Copy input to GPU
    import pycuda.driver as cuda
    np.copyto(inferencer.inputs[0]['host'], input_data.ravel())
    cuda.memcpy_htod_async(inferencer.inputs[0]['device'], inferencer.inputs[0]['host'], inferencer.stream)
    
    # Run inference
    inferencer.context.execute_async_v2(bindings=inferencer.bindings, stream_handle=inferencer.stream.handle)
    
    # Copy output from GPU
    cuda.memcpy_dtoh_async(inferencer.outputs[0]['host'], inferencer.outputs[0]['device'], inferencer.stream)
    inferencer.stream.synchronize()
    
    # Get raw output
    output = inferencer.outputs[0]['host']
    output = np.array(output)
    
    print(f"\nOutput shape: {output.shape}")
    print(f"Output dtype: {output.dtype}")
    print(f"Output min: {np.min(output):.6f}")
    print(f"Output max: {np.max(output):.6f}")
    print(f"Output mean: {np.mean(output):.6f}")
    
    # Reshape based on output_shape
    if output.ndim == 1:
        output = output.reshape(inferencer.output_shape)
        print(f"Reshaped to: {output.shape}")
    
    num_classes = 7
    print(f"\nExpected: [batch, detections, 4+{num_classes}] = [1, N, 11]")
    
    # Try different interpretations
    if output.ndim == 3:
        batch, dim1, dim2 = output.shape
        print(f"\n3D shape: [{batch}, {dim1}, {dim2}]")
        
        if dim1 == 4 + num_classes:
            # [1, 11, N] format
            print("Format: [1, 11, N] - needs transpose")
            output_t = np.transpose(output, (0, 2, 1))
            print(f"After transpose: {output_t.shape}")
            analyze_scores(output_t, num_classes)
        elif dim2 == 4 + num_classes:
            # [1, N, 11] format
            print("Format: [1, N, 11] - correct format")
            analyze_scores(output, num_classes)
        else:
            print(f"Unexpected shape - can't determine format")
    else:
        print(f"Unexpected dimensions: {output.ndim}")
    
    # Now run normal inference to see what it detects
    print("\n" + "=" * 60)
    print("Normal Inference Result:")
    print("=" * 60)
    detections = inferencer.infer_frame(cv2.imread(image_path))
    print(f"Detections found: {len(detections)}")
    for i, det in enumerate(detections):
        x1, y1, x2, y2, conf, class_id = det
        class_name = inferencer.CLASS_NAMES[int(class_id)] if int(class_id) < len(inferencer.CLASS_NAMES) else f"Class {int(class_id)}"
        print(f"  {i+1}. {class_name} (ID: {int(class_id)}) - Conf: {conf:.3f} - BBox: [{int(x1)}, {int(y1)}, {int(x2)}, {int(y2)}]")

def analyze_scores(output, num_classes):
    """Analyze the class scores"""
    print("\n" + "-" * 60)
    print("Class Score Analysis (first 10 detections):")
    print("-" * 60)
    
    boxes = output[0, :10, :4]  # First 10 detections, boxes
    scores = output[0, :10, 4:]  # First 10 detections, class scores
    
    print(f"\nBox coordinates (first detection): {boxes[0]}")
    print(f"Score shape: {scores.shape}")
    print(f"Score min: {np.min(scores):.6f}, max: {np.max(scores):.6f}, mean: {np.mean(scores):.6f}")
    
    # Check if scores need sigmoid
    if np.max(scores) > 1.0 or np.min(scores) < 0.0:
        print("\n⚠️  Scores appear to be LOGITS (need sigmoid)")
        scores_sigmoid = 1.0 / (1.0 + np.exp(-np.clip(scores, -500, 500)))
        print(f"After sigmoid - min: {np.min(scores_sigmoid):.6f}, max: {np.max(scores_sigmoid):.6f}")
        scores = scores_sigmoid
    else:
        print("\n✓ Scores appear to be probabilities (0-1 range)")
    
    CLASS_NAMES = ["Fly Yarn", "Needle Broken", "Set off", "Hole", "Objects", "Oil Spot", "Thread Error"]
    
    print("\nClass scores for first 5 detections:")
    for i in range(min(5, len(scores))):
        class_ids = np.argmax(scores[i], axis=0)
        confidences = np.max(scores[i], axis=0)
        print(f"\nDetection {i+1}:")
        print(f"  Selected class: {CLASS_NAMES[class_ids]} (ID: {class_ids}) - Conf: {confidences:.3f}")
        print(f"  All class scores:")
        for j, name in enumerate(CLASS_NAMES):
            print(f"    {name}: {scores[i, j]:.6f}")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python3 debug_output.py <image_path> <engine_path>")
        sys.exit(1)
    
    image_path = sys.argv[1]
    engine_path = sys.argv[2]
    
    if not os.path.exists(image_path):
        print(f"Error: Image not found: {image_path}")
        sys.exit(1)
    
    if not os.path.exists(engine_path):
        print(f"Error: Engine not found: {engine_path}")
        sys.exit(1)
    
    analyze_output(image_path, engine_path)

