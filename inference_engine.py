#!/usr/bin/env python3
"""
YOLOv8 TensorRT Inference Script for Jetson Nano
Test fabric defect detection using .engine model file
"""

import cv2
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import argparse
import os
from pathlib import Path
import time

# YOLOv8 class names (update based on your dataset)
CLASS_NAMES = [
    'Fly Yarn',
    'Needle Broken', 
    'Set off',
    'Hole',
    'Objects',
    'Oil Spot',
    'Thread Error'
]

class YOLOv8TensorRTInference:
    def __init__(self, engine_path, conf_threshold=0.5, iou_threshold=0.45):
        """
        Initialize TensorRT inference engine
        
        Args:
            engine_path: Path to .engine file
            conf_threshold: Confidence threshold for detections
            iou_threshold: IoU threshold for NMS
        """
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.engine_path = engine_path
        
        # Initialize TensorRT
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        
        # Load engine
        print(f"Loading TensorRT engine from: {engine_path}")
        with open(engine_path, 'rb') as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
        
        self.context = self.engine.create_execution_context()
        
        # Get input/output shapes
        self.input_shape = self.engine.get_binding_shape(0)
        self.output_shape = self.engine.get_binding_shape(1)
        
        print(f"Input shape: {self.input_shape}")
        print(f"Output shape: {self.output_shape}")
        
        # Allocate GPU memory
        self.inputs, self.outputs, self.bindings, self.stream = self.allocate_buffers()
        
    def allocate_buffers(self):
        """Allocate GPU memory for inputs and outputs"""
        inputs = []
        outputs = []
        bindings = []
        stream = cuda.Stream()
        
        for binding in self.engine:
            size = trt.volume(self.engine.get_binding_shape(binding)) * self.engine.max_batch_size
            dtype = trt.nptype(self.engine.get_binding_dtype(binding))
            
            # Allocate host and device buffers
            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            
            bindings.append(int(device_mem))
            
            if self.engine.binding_is_input(binding):
                inputs.append({'host': host_mem, 'device': device_mem})
            else:
                outputs.append({'host': host_mem, 'device': device_mem})
        
        return inputs, outputs, bindings, stream
    
    def preprocess_image(self, image_path, input_size=640):
        """
        Preprocess image for YOLOv8 inference
        
        Args:
            image_path: Path to input image
            input_size: Model input size (default 640)
        
        Returns:
            Preprocessed image array and original image
        """
        # Read image
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not read image from {image_path}")
        
        original_img = img.copy()
        h, w = img.shape[:2]
        
        # Calculate scale to maintain aspect ratio
        scale = min(input_size / w, input_size / h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        # Resize with aspect ratio
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        # Create padded image
        padded = np.full((input_size, input_size, 3), 114, dtype=np.uint8)
        padded[:new_h, :new_w] = resized
        
        # Convert BGR to RGB and normalize
        padded = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        padded = padded.astype(np.float32) / 255.0
        
        # Transpose to CHW format
        padded = np.transpose(padded, (2, 0, 1))
        
        # Add batch dimension
        padded = np.expand_dims(padded, axis=0)
        
        return padded, original_img, scale, (w, h)
    
    def preprocess_frame(self, frame, input_size=640):
        """
        Preprocess a numpy array (frame) for YOLOv8 inference
        
        Args:
            frame: Input frame as numpy array (BGR format from OpenCV)
            input_size: Model input size (default 640)
        
        Returns:
            Preprocessed image array, original frame, scale, and original size
        """
        if frame is None:
            raise ValueError("Frame is None")
        
        original_frame = frame.copy()
        h, w = frame.shape[:2]
        
        # Calculate scale to maintain aspect ratio
        scale = min(input_size / w, input_size / h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        # Resize with aspect ratio
        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        # Create padded image
        padded = np.full((input_size, input_size, 3), 114, dtype=np.uint8)
        padded[:new_h, :new_w] = resized
        
        # Convert BGR to RGB and normalize
        padded = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        padded = padded.astype(np.float32) / 255.0
        
        # Transpose to CHW format
        padded = np.transpose(padded, (2, 0, 1))
        
        # Add batch dimension
        padded = np.expand_dims(padded, axis=0)
        
        return padded, original_frame, scale, (w, h)
    
    def postprocess_output(self, output, scale, orig_size, conf_threshold=None):
        """
        Postprocess YOLOv8 output to get bounding boxes
        
        Args:
            output: Raw model output
            scale: Scale factor from preprocessing
            orig_size: Original image size (width, height)
            conf_threshold: Confidence threshold (uses self.conf_threshold if None)
        
        Returns:
            List of detections with [x1, y1, x2, y2, conf, class_id]
        """
        if conf_threshold is None:
            conf_threshold = self.conf_threshold
        
        # YOLOv8 TensorRT output format: [1, num_features, num_detections] = [1, 11, 8400]
        # Where 11 = 4 (bbox) + 7 (classes)
        # Need to transpose to [1, num_detections, num_features]
        output = np.array(output)
        
        # Reshape to match output_shape: (1, 11, 8400)
        if len(output.shape) == 1:
            # Flattened, reshape based on output_shape
            output = output.reshape(self.output_shape)
        
        # Handle output shape: (1, 11, 8400) -> transpose to (1, 8400, 11)
        if len(output.shape) == 3:
            batch_size, num_features, num_detections = output.shape
            # Transpose: [batch, features, detections] -> [batch, detections, features]
            output = np.transpose(output, (0, 2, 1))  # (1, 8400, 11)
            batch_size, num_detections, num_features = output.shape
        elif len(output.shape) == 2:
            # Handle 2D case
            if output.shape[0] < output.shape[1]:
                # [features, detections] -> transpose to [detections, features]
                output = output.T
                num_detections, num_features = output.shape
                output = output.reshape(1, num_detections, num_features)
            else:
                # [detections, features]
                num_detections, num_features = output.shape
                output = output.reshape(1, num_detections, num_features)
            batch_size, num_detections, num_features = output.shape
        else:
            # Fallback
            num_classes = len(CLASS_NAMES)
            total_elements = output.size
            num_detections = total_elements // (num_classes + 4)
            output = output.reshape(1, num_detections, num_classes + 4)
            batch_size, num_detections, num_features = output.shape
        
        # Extract boxes and scores from [batch, detections, features] format
        boxes = output[0, :, :4]  # [num_detections, 4] - format: [x_center, y_center, width, height]
        scores = output[0, :, 4:]  # [num_detections, num_classes]
        
        # Apply sigmoid to scores if needed (YOLOv8 outputs logits)
        # Check if scores need normalization (if max > 1, likely logits)
        if np.max(scores) > 1.0:
            # Apply sigmoid to normalize to [0, 1]
            scores = 1.0 / (1.0 + np.exp(-scores))
        
        # Get class IDs and confidences
        class_ids = np.argmax(scores, axis=1)  # [num_detections]
        confidences = np.max(scores, axis=1)   # [num_detections]
        
        # Clip confidences to [0, 1] range
        confidences = np.clip(confidences, 0.0, 1.0)
        
        detections = []
        
        for i in range(num_detections):
            conf = confidences[i]
            if conf < conf_threshold:
                continue
            
            class_id = int(class_ids[i])
            box = boxes[i]
            
            # Validate class_id is within valid range
            if class_id < 0 or class_id >= len(CLASS_NAMES):
                # Skip invalid class IDs
                continue
            
            # YOLOv8 outputs normalized coordinates [0-1] for center and size
            x_center, y_center, width, height = box
            
            # Ensure coordinates are in valid range [0, 1]
            x_center = np.clip(x_center, 0.0, 1.0)
            y_center = np.clip(y_center, 0.0, 1.0)
            width = np.clip(width, 0.0, 1.0)
            height = np.clip(height, 0.0, 1.0)
            
            # Convert to pixel coordinates (assuming input was 640x640)
            img_size = 640  # Model input size
            x_center_px = x_center * img_size
            y_center_px = y_center * img_size
            width_px = width * img_size
            height_px = height * img_size
            
            # Scale to original image size (account for padding/letterbox)
            x_center_px = x_center_px / scale
            y_center_px = y_center_px / scale
            width_px = width_px / scale
            height_px = height_px / scale
            
            # Convert center format to corner format
            x1 = int(x_center_px - width_px / 2)
            y1 = int(y_center_px - height_px / 2)
            x2 = int(x_center_px + width_px / 2)
            y2 = int(y_center_px + height_px / 2)
            
            # Clip to image boundaries
            x1 = max(0, min(x1, orig_size[0]))
            y1 = max(0, min(y1, orig_size[1]))
            x2 = max(0, min(x2, orig_size[0]))
            y2 = max(0, min(y2, orig_size[1]))
            
            # Only add if box is valid
            if x2 > x1 and y2 > y1:
                detections.append([x1, y1, x2, y2, float(conf), int(class_id)])
        
        # Apply NMS
        if len(detections) > 0:
            detections = np.array(detections)
            boxes_nms = detections[:, :4].astype(np.float32)
            scores_nms = detections[:, 4].astype(np.float32)
            
            # Use OpenCV NMS
            indices = cv2.dnn.NMSBoxes(
                boxes_nms.tolist(),
                scores_nms.tolist(),
                conf_threshold,
                self.iou_threshold
            )
            
            if len(indices) > 0:
                indices = indices.flatten()
                detections = detections[indices].tolist()
            else:
                detections = []
        
        return detections
    
    def infer(self, image_path):
        """
        Run inference on an image
        
        Args:
            image_path: Path to input image
        
        Returns:
            Tuple of (original_image, detections)
        """
        # Preprocess
        input_data, original_img, scale, orig_size = self.preprocess_image(image_path)
        
        # Copy input to GPU
        np.copyto(self.inputs[0]['host'], input_data.ravel())
        cuda.memcpy_htod_async(self.inputs[0]['device'], self.inputs[0]['host'], self.stream)
        
        # Run inference
        self.context.execute_async_v2(bindings=self.bindings, stream_handle=self.stream.handle)
        
        # Copy output from GPU
        cuda.memcpy_dtoh_async(self.outputs[0]['host'], self.outputs[0]['device'], self.stream)
        self.stream.synchronize()
        
        # Get output
        output = self.outputs[0]['host']
        
        # Postprocess
        detections = self.postprocess_output(output, scale, orig_size)
        
        return original_img, detections
    
    def infer_frame(self, frame):
        """
        Run inference on a numpy array frame (for video/RTSP streams)
        Uses improved postprocessing from trt_utils.py
        
        Args:
            frame: Input frame as numpy array (BGR format from OpenCV)
        
        Returns:
            List of detections with [x1, y1, x2, y2, conf, class_id]
        """
        # Import improved postprocessing
        import sys
        import os
        _script_dir = os.path.dirname(os.path.abspath(__file__))
        _inference_dir = os.path.join(_script_dir, 'inference')
        if _inference_dir not in sys.path:
            sys.path.insert(0, _inference_dir)
        
        try:
            from trt_utils import postprocess_trt_output
        except ImportError:
            # Fallback to old postprocessing if trt_utils not available
            return self._infer_frame_legacy(frame)
        
        # Preprocess frame
        input_data, original_frame, scale, orig_size = self.preprocess_frame(frame)
        
        # Copy input to GPU
        np.copyto(self.inputs[0]['host'], input_data.ravel())
        cuda.memcpy_htod_async(self.inputs[0]['device'], self.inputs[0]['host'], self.stream)
        
        # Run inference
        self.context.execute_async_v2(bindings=self.bindings, stream_handle=self.stream.handle)
        
        # Copy output from GPU
        cuda.memcpy_dtoh_async(self.outputs[0]['host'], self.outputs[0]['device'], self.stream)
        self.stream.synchronize()
        
        # Get output
        output = self.outputs[0]['host']
        
        # Use improved postprocessing
        detections = postprocess_trt_output(
            output, 
            self.output_shape, 
            scale, 
            orig_size, 
            self.conf_threshold, 
            self.iou_threshold,
            input_size=640
        )
        
        return detections
    
    def _infer_frame_legacy(self, frame):
        """Legacy infer_frame using old postprocessing (fallback)"""
        input_data, original_frame, scale, orig_size = self.preprocess_frame(frame)
        np.copyto(self.inputs[0]['host'], input_data.ravel())
        cuda.memcpy_htod_async(self.inputs[0]['device'], self.inputs[0]['host'], self.stream)
        self.context.execute_async_v2(bindings=self.bindings, stream_handle=self.stream.handle)
        cuda.memcpy_dtoh_async(self.outputs[0]['host'], self.outputs[0]['device'], self.stream)
        self.stream.synchronize()
        output = self.outputs[0]['host']
        detections = self.postprocess_output(output, scale, orig_size)
        return detections
    
    def draw_detections(self, image, detections):
        """
        Draw bounding boxes and labels on image
        Uses improved drawing from trt_utils.py
        
        Args:
            image: Input image
            detections: List of detections
        
        Returns:
            Annotated image
        """
        # Import improved drawing function
        import sys
        import os
        _script_dir = os.path.dirname(os.path.abspath(__file__))
        _inference_dir = os.path.join(_script_dir, 'inference')
        if _inference_dir not in sys.path:
            sys.path.insert(0, _inference_dir)
        
        try:
            from trt_utils import draw_detections as draw_detections_improved
            return draw_detections_improved(image, detections)
        except ImportError:
            # Fallback to old drawing if trt_utils not available
            return self._draw_detections_legacy(image, detections)
    
    def _draw_detections_legacy(self, image, detections):
        """Legacy draw_detections (fallback)"""
        annotated = image.copy()
        for det in detections:
            x1, y1, x2, y2, conf, class_id = det
            color = (0, 0, 255)
            cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            if int(class_id) < len(CLASS_NAMES):
                label = f"{CLASS_NAMES[int(class_id)]}: {conf:.2f}"
            else:
                label = f"Class {int(class_id)}: {conf:.2f}"
            (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(annotated, (int(x1), int(y1) - text_height - baseline - 5), (int(x1) + text_width, int(y1)), color, -1)
            cv2.putText(annotated, label, (int(x1), int(y1) - baseline - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        return annotated


def main():
    parser = argparse.ArgumentParser(description='YOLOv8 TensorRT Inference for Fabric Defect Detection')
    parser.add_argument('--engine', type=str, required=True, help='Path to .engine model file')
    parser.add_argument('--image', type=str, default='test.jpg', help='Path to test image (default: test.jpg)')
    parser.add_argument('--conf', type=float, default=0.5, help='Confidence threshold (default: 0.5)')
    parser.add_argument('--iou', type=float, default=0.45, help='IoU threshold for NMS (default: 0.45)')
    parser.add_argument('--output', type=str, default='result.jpg', help='Output image path (default: result.jpg)')
    parser.add_argument('--show', action='store_true', help='Display result image')
    
    args = parser.parse_args()
    
    # Check if files exist
    if not os.path.exists(args.engine):
        print(f"Error: Engine file not found: {args.engine}")
        return
    
    if not os.path.exists(args.image):
        print(f"Error: Image file not found: {args.image}")
        return
    
    print("=" * 60)
    print("YOLOv8 TensorRT Inference - Fabric Defect Detection")
    print("=" * 60)
    print(f"Engine: {args.engine}")
    print(f"Image: {args.image}")
    print(f"Confidence threshold: {args.conf}")
    print(f"IoU threshold: {args.iou}")
    print("=" * 60)
    
    # Initialize inference engine
    try:
        inferencer = YOLOv8TensorRTInference(args.engine, args.conf, args.iou)
    except Exception as e:
        print(f"Error initializing inference engine: {e}")
        return
    
    # Run inference
    print(f"\nRunning inference on {args.image}...")
    start_time = time.time()
    
    try:
        image, detections = inferencer.infer(args.image)
        inference_time = time.time() - start_time
        
        print(f"Inference time: {inference_time*1000:.2f} ms")
        print(f"Detections found: {len(detections)}")
        
        # Print detection details
        if len(detections) > 0:
            print("\nDetection Details:")
            print("-" * 60)
            for i, det in enumerate(detections, 1):
                x1, y1, x2, y2, conf, class_id = det
                class_name = CLASS_NAMES[int(class_id)] if int(class_id) < len(CLASS_NAMES) else f"Class {int(class_id)}"
                print(f"  Defect {i}:")
                print(f"    Class: {class_name}")
                print(f"    Confidence: {conf:.4f}")
                print(f"    BBox: [{int(x1)}, {int(y1)}, {int(x2)}, {int(y2)}]")
        else:
            print("\n✅ No defects detected - Fabric is good!")
        
        # Draw detections
        annotated_image = inferencer.draw_detections(image, detections)
        
        # Save result
        cv2.imwrite(args.output, annotated_image)
        print(f"\n✅ Result saved to: {args.output}")
        
        # Display if requested
        if args.show:
            cv2.imshow('Fabric Defect Detection', annotated_image)
            print("\nPress any key to close the window...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        
    except Exception as e:
        print(f"Error during inference: {e}")
        import traceback
        traceback.print_exc()
    
    print("=" * 60)


if __name__ == '__main__':
    main()

