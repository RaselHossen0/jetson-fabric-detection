#!/usr/bin/env python3
"""
Shared TensorRT utilities for postprocessing and drawing
Based on the working implementation from trt_single_image.py
"""

import cv2
import numpy as np

# Class names (should match your model)
CLASS_NAMES = [
    "Fly Yarn",
    "Needle Broken",
    "Set off",
    "Hole",
    "Objects",
    "Oil Spot",
    "Thread Error",
]


def letterbox(img, new_size=640, color=114):
    """Resize with unchanged aspect ratio and padding."""
    h, w = img.shape[:2]
    s = new_size / max(h, w)
    nh, nw = int(h * s), int(w * s)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((new_size, new_size, 3), color, dtype=np.uint8)
    canvas[:nh, :nw] = resized
    return canvas, s, (w, h)


def postprocess_trt_output(output, output_shape, scale, orig_size, conf_thres=0.5, iou_thres=0.45, input_size=640):
    """
    Robust YOLOv8-style postprocess for TensorRT output.
    Handles outputs that are either normalized (0–1) or pixel (0–input_size).
    Output expected as [1, C, N] or [1, N, C], where C = 4 + num_classes.
    
    Args:
        output: Raw TensorRT output array
        output_shape: Expected output shape from engine
        scale: Scale factor from letterbox preprocessing
        orig_size: Original image size (width, height)
        conf_thres: Confidence threshold
        iou_thres: IoU threshold for NMS
        input_size: Model input size (default 640)
    
    Returns:
        List of detections: [x1, y1, x2, y2, conf, class_id]
    """
    num_classes = len(CLASS_NAMES)
    out = np.array(output)
    
    # Reshape
    if out.ndim == 1:
        out = out.reshape(output_shape)
    
    # To [1, N, C] where C = 4 + num_classes
    if out.ndim == 3:
        if out.shape[1] == 4 + num_classes:
            # [1, C, N] -> [1, N, C]
            out = np.transpose(out, (0, 2, 1))
        elif out.shape[2] == 4 + num_classes:
            # Already [1, N, C]
            pass
        else:
            print("[WARN] Unexpected output shape:", out.shape)
            return []
    else:
        print("[WARN] Unexpected output dimensions:", out.ndim)
        return []
    
    if out.shape[2] != 4 + num_classes:
        print("[WARN] Output last dim != 4+num_classes, shape:", out.shape)
        return []
    
    _, num_det, _ = out.shape
    boxes = out[0, :, :4]  # [num_detections, 4] - [x_center, y_center, width, height]
    scores = out[0, :, 4:]  # [num_detections, num_classes]
    
    # Apply sigmoid to scores if they appear to be logits (YOLOv8 outputs logits)
    # Check if scores need normalization (if max > 1 or min < 0, likely logits)
    score_max = np.max(scores) if scores.size > 0 else 0.0
    score_min = np.min(scores) if scores.size > 0 else 0.0
    
    # Check if scores are very small (like 0.001) - might need different interpretation
    # Some YOLOv8 models output very low probabilities that need scaling
    if score_max > 1.0 or score_min < 0.0:
        # Apply sigmoid: 1 / (1 + exp(-x))
        scores = 1.0 / (1.0 + np.exp(-np.clip(scores, -500, 500)))  # Clip to avoid overflow
    elif score_max < 0.01 and score_max > 0:
        # Very small probabilities - might be unnormalized, try multiplying by 100 or using as-is with lower threshold
        # For now, use as-is but note that threshold should be much lower
        pass
    
    # Determine coord scale: normalized vs pixel
    max_coord = float(np.max(np.abs(boxes))) if boxes.size > 0 else 0.0
    img_size = float(input_size)
    if max_coord <= 1.5:
        # normalized 0–1, convert to pixels
        boxes = boxes * img_size
    # else: assume already in [0, img_size] (pixel coordinates)
    
    class_ids = np.argmax(scores, axis=1)
    confidences = np.max(scores, axis=1)
    
    # Auto-adjust confidence threshold if scores are very low
    # If max confidence is very low, auto-adjust threshold to be reasonable
    max_conf = np.max(confidences) if len(confidences) > 0 else 0.0
    if max_conf < 0.01 and conf_thres >= 0.1:
        # Scores are very low, auto-adjust threshold to 50% of max confidence
        auto_threshold = max(0.0001, max_conf * 0.5)
        if conf_thres > auto_threshold:
            print(f"[INFO] Model outputs very low confidences (max: {max_conf:.6f}). Auto-adjusting threshold from {conf_thres:.6f} to {auto_threshold:.6f}")
            conf_thres = auto_threshold
    elif max_conf < conf_thres:
        # If max confidence is lower than threshold, warn user
        print(f"[WARN] Max confidence ({max_conf:.6f}) is lower than threshold ({conf_thres:.6f}). No detections will be found. Consider lowering --conf to {max_conf * 0.5:.6f} or lower.")
    
    orig_w, orig_h = orig_size
    dets = []
    
    for i in range(num_det):
        conf = float(confidences[i])
        if conf < conf_thres:
            continue
        
        cls = int(class_ids[i])
        if cls < 0 or cls >= len(CLASS_NAMES):
            continue
        
        x_c, y_c, w, h = boxes[i]
        
        # undo letterbox scale
        x_c /= scale
        y_c /= scale
        w /= scale
        h /= scale
        
        x1 = int(x_c - w / 2)
        y1 = int(y_c - h / 2)
        x2 = int(x_c + w / 2)
        y2 = int(y_c + h / 2)
        
        x1 = max(0, min(x1, orig_w))
        y1 = max(0, min(y1, orig_h))
        x2 = max(0, min(x2, orig_w))
        y2 = max(0, min(y2, orig_h))
        
        if x2 <= x1 or y2 <= y1:
            continue
        
        dets.append([x1, y1, x2, y2, conf, cls])
    
    if not dets:
        return []
    
    dets = np.array(dets)
    boxes_xyxy = dets[:, :4].astype(np.float32)
    scores = dets[:, 4].astype(np.float32)
    
    # For NMS: convert to [x, y, w, h] format
    boxes_xywh = boxes_xyxy.copy()
    boxes_xywh[:, 2] = boxes_xywh[:, 2] - boxes_xywh[:, 0]  # width
    boxes_xywh[:, 3] = boxes_xywh[:, 3] - boxes_xywh[:, 1]  # height
    
    idxs = cv2.dnn.NMSBoxes(
        boxes_xywh.tolist(),
        scores.tolist(),
        conf_thres,
        iou_thres,
    )
    if len(idxs) == 0:
        return []
    
    idxs = np.array(idxs).flatten()
    return dets[idxs].tolist()


def draw_detections(img, detections):
    """
    Draw bounding boxes and labels on image.
    
    Args:
        img: Input image (BGR format)
        detections: List of detections [x1, y1, x2, y2, conf, class_id]
    
    Returns:
        Annotated image
    """
    out = img.copy()
    for x1, y1, x2, y2, conf, cls in detections:
        cls = int(cls)
        name = CLASS_NAMES[cls] if 0 <= cls < len(CLASS_NAMES) else f"cls_{cls}"
        color = (0, 0, 255)  # Red for defects
        
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        label = f"{name}: {conf:.2f}"
        
        (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(
            out,
            (int(x1), int(y1) - th - bl - 4),
            (int(x1) + tw, int(y1)),
            color,
            -1,
        )
        cv2.putText(
            out,
            label,
            (int(x1), int(y1) - bl - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )
    return out

