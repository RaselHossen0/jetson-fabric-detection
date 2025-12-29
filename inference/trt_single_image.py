#!/usr/bin/env python3
"""
Run TensorRT YOLO-style engine on a single image and save an annotated result.
Uses a robust postprocess that auto-detects whether boxes are normalized (0–1)
or already in pixels (0–input_size).
"""

import os
import sys
import time
import argparse

import cv2
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit  # initialize CUDA context


# EDIT to match your dataset classes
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


class TRTImageDetector:
    def __init__(self, engine_path, conf_thres=0.5, iou_thres=0.45):
        self.engine_path = engine_path
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres

        self.logger = trt.Logger(trt.Logger.WARNING)

        print(f"[TRT] Loading engine from: {engine_path}")
        with open(engine_path, "rb") as f:
            runtime = trt.Runtime(self.logger)
            self.engine = runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError("Failed to load TensorRT engine")

        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("Failed to create TensorRT context")

        self.input_binding = 0
        self.output_binding = 1

        self.input_shape = list(self.engine.get_binding_shape(self.input_binding))
        self.output_shape = list(self.engine.get_binding_shape(self.output_binding))

        print(f"[TRT] Raw input shape:  {self.input_shape}")
        print(f"[TRT] Raw output shape: {self.output_shape}")

        # Resolve dynamic dims if any
        for i, d in enumerate(self.input_shape):
            if d < 0:
                self.input_shape[i] = self.context.get_binding_shape(self.input_binding)[i]
        for i, d in enumerate(self.output_shape):
            if d < 0:
                self.output_shape[i] = self.context.get_binding_shape(self.output_binding)[i]

        print(f"[TRT] Resolved input shape:  {self.input_shape}")
        print(f"[TRT] Resolved output shape: {self.output_shape}")

        self.input_h = self.input_shape[2]
        self.input_w = self.input_shape[3]

        self._allocate_buffers()

    def _allocate_buffers(self):
        def volume(shape):
            v = 1
            for s in shape:
                v *= s
            return v

        self.input_size = volume(self.input_shape)
        self.output_size = volume(self.output_shape)

        self.input_host = cuda.pagelocked_empty(self.input_size, dtype=np.float32)
        self.output_host = cuda.pagelocked_empty(self.output_size, dtype=np.float32)
        self.input_device = cuda.mem_alloc(self.input_host.nbytes)
        self.output_device = cuda.mem_alloc(self.output_host.nbytes)
        self.stream = cuda.Stream()
        self.bindings = [int(self.input_device), int(self.output_device)]

    def _preprocess(self, img):
        lb, scale, orig_size = letterbox(img, new_size=self.input_w)
        rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        chw = np.transpose(rgb, (2, 0, 1))
        blob = np.expand_dims(chw, axis=0).astype(np.float32)
        return blob, scale, orig_size

    def _postprocess(self, output, scale, orig_size):
        """
        Robust YOLOv8-style postprocess.
        Handles outputs that are either normalized (0–1) or pixel (0–input_size).
        Output expected as [1, C, N] or [1, N, C], where C = 4 + num_classes.
        """
        num_classes = len(CLASS_NAMES)
        out = np.array(output)

        # Reshape
        if out.ndim == 1:
            out = out.reshape(self.output_shape)

        # To [1, N, C]
        if out.ndim == 3:
            if out.shape[1] == 4 + num_classes:
                out = np.transpose(out, (0, 2, 1))
        else:
            print("[WARN] Unexpected output shape:", out.shape)
            return []

        if out.shape[2] != 4 + num_classes:
            print("[WARN] Output last dim != 4+num_classes, shape:", out.shape)
            return []

        _, num_det, _ = out.shape
        boxes = out[0, :, :4]
        scores = out[0, :, 4:]

        # Determine coord scale: normalized vs pixel
        max_coord = float(np.max(np.abs(boxes))) if boxes.size > 0 else 0.0
        img_size = float(self.input_w)
        if max_coord <= 1.5:
            # normalized 0–1
            boxes = boxes * img_size
        # else: assume already in [0, img_size]

        class_ids = np.argmax(scores, axis=1)
        confidences = np.max(scores, axis=1)

        orig_w, orig_h = orig_size
        dets = []

        for i in range(num_det):
            conf = float(confidences[i])
            if conf < self.conf_thres:
                continue

            cls = int(class_ids[i])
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

        # For NMS: [x, y, w, h]
        boxes_xywh = boxes_xyxy.copy()
        boxes_xywh[:, 2] = boxes_xywh[:, 2] - boxes_xywh[:, 0]
        boxes_xywh[:, 3] = boxes_xywh[:, 3] - boxes_xywh[:, 1]

        idxs = cv2.dnn.NMSBoxes(
            boxes_xywh.tolist(),
            scores.tolist(),
            self.conf_thres,
            self.iou_thres,
        )
        if len(idxs) == 0:
            return []

        idxs = np.array(idxs).flatten()
        return dets[idxs].tolist()

    def infer_image(self, img):
        blob, scale, orig_size = self._preprocess(img)

        np.copyto(self.input_host, blob.ravel())
        cuda.memcpy_htod_async(self.input_device, self.input_host, self.stream)

        self.context.execute_async_v2(
            bindings=self.bindings, stream_handle=self.stream.handle
        )

        cuda.memcpy_dtoh_async(self.output_host, self.output_device, self.stream)
        self.stream.synchronize()

        dets = self._postprocess(self.output_host, scale, orig_size)
        return dets

    def draw(self, img, dets):
        out = img.copy()
        for x1, y1, x2, y2, conf, cls in dets:
            cls = int(cls)
            name = CLASS_NAMES[cls] if 0 <= cls < len(CLASS_NAMES) else f"cls_{cls}"
            color = (0, 0, 255)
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


def main():
    parser = argparse.ArgumentParser("Single-image TensorRT inference")
    parser.add_argument("--engine", type=str, required=True, help="Path to .engine")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument("--conf", type=float, default=0.5, help="Conf threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="IoU threshold")
    parser.add_argument("--output", type=str, default="result_trt.jpg", help="Output path")
    args = parser.parse_args()

    if not os.path.exists(args.engine):
        print(f"[ERR] Engine not found: {args.engine}")
        sys.exit(1)
    if not os.path.exists(args.image):
        print(f"[ERR] Image not found: {args.image}")
        sys.exit(1)

    img = cv2.imread(args.image)
    if img is None:
        print(f"[ERR] Could not read image: {args.image}")
        sys.exit(1)

    det = TRTImageDetector(args.engine, args.conf, args.iou)

    print("========================================")
    print(f"Engine : {args.engine}")
    print(f"Image  : {args.image}")
    print(f"Conf   : {args.conf}")
    print(f"IoU    : {args.iou}")
    print("========================================")

    t0 = time.time()
    detections = det.infer_image(img)
    dt = (time.time() - t0) * 1000.0
    print(f"Inference time: {dt:.2f} ms")
    print(f"Detections found: {len(detections)}")

    if detections:
        print("Detection details:")
        for i, d in enumerate(detections, 1):
            x1, y1, x2, y2, conf, cls = d
            cls = int(cls)
            name = CLASS_NAMES[cls] if 0 <= cls < len(CLASS_NAMES) else f"cls_{cls}"
            print(f"  {i}. {name} conf={conf:.3f} bbox={[int(x1), int(y1), int(x2), int(y2)]}")

    annotated = det.draw(img, detections)
    cv2.imwrite(args.output, annotated)
    print(f"Saved annotated image to: {args.output}")


if __name__ == "__main__":
    main()
