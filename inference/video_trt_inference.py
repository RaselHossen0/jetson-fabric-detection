
#!/usr/bin/env python3
"""
TensorRT video inference on Jetson Nano.

- Loads a YOLO-style TensorRT .engine model
- Reads from a video file or webcam
- Draws detections and shows them in a window (press q to quit)
"""

import os
import sys
import time
import argparse

import cv2
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit  # Initialize CUDA context


# TODO: EDIT THESE CLASS NAMES TO MATCH YOUR MODEL
CLASS_NAMES = [
    "class_0",
    "class_1",
    "class_2",
    "class_3",
    "class_4",
    "class_5",
    "class_6",
]


def has_display() -> bool:
    """
    Check if a usable X11 display is available.
    We only look at the DISPLAY env var to avoid creating any windows
    in environments where GTK cannot open a display (e.g. pure SSH).
    """
    disp = os.environ.get("DISPLAY")
    return bool(disp)


def letterbox(frame, new_size):
    """Resize with unchanged aspect ratio and padding."""
    h, w = frame.shape[:2]
    new_w, new_h = new_size, new_size

    scale = min(new_w / w, new_h / h)
    resized_w = int(w * scale)
    resized_h = int(h * scale)

    resized = cv2.resize(frame, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((new_h, new_w, 3), 114, dtype=np.uint8)
    canvas[:resized_h, :resized_w] = resized

    return canvas, scale, (w, h)


class TRTDetector:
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

        # Assume single input/output
        self.input_binding = 0
        self.output_binding = 1

        self.input_shape = list(self.engine.get_binding_shape(self.input_binding))
        self.output_shape = list(self.engine.get_binding_shape(self.output_binding))

        print(f"[TRT] Raw input shape:  {self.input_shape}")
        print(f"[TRT] Raw output shape: {self.output_shape}")

        # Resolve dynamic dims if present
        for i, d in enumerate(self.input_shape):
            if d < 0:
                self.input_shape[i] = self.context.get_binding_shape(self.input_binding)[i]
        for i, d in enumerate(self.output_shape):
            if d < 0:
                self.output_shape[i] = self.context.get_binding_shape(self.output_binding)[i]

        print(f"[TRT] Resolved input shape:  {self.input_shape}")
        print(f"[TRT] Resolved output shape: {self.output_shape}")

        # Expect input like [1, 3, H, W]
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

    def preprocess(self, frame):
        """Prepare frame for inference: letterbox, BGR->RGB, normalize, CHW."""
        img_lb, scale, orig_size = letterbox(frame, self.input_w)
        img_rgb = cv2.cvtColor(img_lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        chw = np.transpose(img_rgb, (2, 0, 1))
        blob = np.expand_dims(chw, axis=0).astype(np.float32)
        return blob, scale, orig_size

    def postprocess(self, output, scale, orig_size):
        """
        Postprocess YOLOv8-style output.
        Assumes output is [1, N, 4+num_classes] or [1, 4+num_classes, N].
        """
        num_classes = len(CLASS_NAMES)

        out = np.array(output)
        if out.ndim == 1:
            out = out.reshape(self.output_shape)

        # Bring to [1, N, C] where C = 4 + num_classes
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

        class_ids = np.argmax(scores, axis=1)
        confidences = np.max(scores, axis=1)

        img_w, img_h = orig_size
        detections = []

        for i in range(num_det):
            conf = float(confidences[i])
            if conf < self.conf_thres:
                continue

            cls = int(class_ids[i])
            x_c, y_c, w, h = boxes[i]

            # Assuming normalized coords
            img_size = self.input_w
            x_c *= img_size
            y_c *= img_size
            w *= img_size
            h *= img_size

            # Undo letterbox scale
            x_c /= scale
            y_c /= scale
            w /= scale
            h /= scale

            x1 = int(x_c - w / 2)
            y1 = int(y_c - h / 2)
            x2 = int(x_c + w / 2)
            y2 = int(y_c + h / 2)

            x1 = max(0, min(x1, img_w))
            y1 = max(0, min(y1, img_h))
            x2 = max(0, min(x2, img_w))
            y2 = max(0, min(y2, img_h))

            if x2 <= x1 or y2 <= y1:
                continue

            detections.append([x1, y1, x2, y2, conf, cls])

        if not detections:
            return []

        dets = np.array(detections)
        boxes_xyxy = dets[:, :4].astype(np.float32)
        scores = dets[:, 4].astype(np.float32)

        # Convert to [x, y, w, h] for NMS
        boxes_xywh = boxes_xyxy.copy()
        boxes_xywh[:, 2] = boxes_xywh[:, 2] - boxes_xywh[:, 0]
        boxes_xywh[:, 3] = boxes_xywh[:, 3] - boxes_xywh[:, 1]

        idxs = cv2.dnn.NMSBoxes(
            bboxes=boxes_xywh.tolist(),
            scores=scores.tolist(),
            score_threshold=self.conf_thres,
            nms_threshold=self.iou_thres,
        )
        if len(idxs) == 0:
            return []

        idxs = np.array(idxs).flatten()
        return dets[idxs].tolist()

    def infer_frame(self, frame):
        blob, scale, orig_size = self.preprocess(frame)

        # Copy to device
        np.copyto(self.input_host, blob.ravel())
        cuda.memcpy_htod_async(self.input_device, self.input_host, self.stream)

        # Run inference
        self.context.execute_async_v2(
            bindings=self.bindings,
            stream_handle=self.stream.handle,
        )

        # Copy back
        cuda.memcpy_dtoh_async(self.output_host, self.output_device, self.stream)
        self.stream.synchronize()

        dets = self.postprocess(self.output_host, scale, orig_size)
        return dets

    def draw(self, frame, detections):
        img = frame.copy()
        for x1, y1, x2, y2, conf, cls in detections:
            cls = int(cls)
            name = CLASS_NAMES[cls] if 0 <= cls < len(CLASS_NAMES) else f"cls_{cls}"
            color = (0, 0, 255)

            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            label = f"{name}: {conf:.2f}"

            (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(
                img,
                (int(x1), int(y1) - th - bl - 4),
                (int(x1) + tw, int(y1)),
                color,
                -1,
            )
            cv2.putText(
                img,
                label,
                (int(x1), int(y1) - bl - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )
        return img


def run():
    parser = argparse.ArgumentParser(
        description="TensorRT video inference (Jetson Nano)"
    )
    parser.add_argument(
        "--engine", type=str, required=True, help="Path to TensorRT engine (.engine)"
    )
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Video path or '0' for webcam",
    )
    parser.add_argument(
        "--conf", type=float, default=0.5, help="Confidence threshold (default 0.5)"
    )
    parser.add_argument(
        "--iou", type=float, default=0.45, help="IoU threshold (default 0.45)"
    )
    parser.add_argument(
        "--save-video",
        action="store_true",
        help="Save annotated video to file (headless-friendly)",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="output_trt.mp4",
        help="Output video file path when --save-video is used (default: output_trt.mp4)",
    )
    args = parser.parse_args()

    if not os.path.exists(args.engine):
        print(f"[ERR] Engine not found: {args.engine}")
        sys.exit(1)

    print("====================================")
    print(" TensorRT Video Inference (Jetson) ")
    print("====================================")
    print(f"Engine : {args.engine}")
    print(f"Source : {args.source}")
    print(f"Conf   : {args.conf}")
    print(f"IoU    : {args.iou}")
    if has_display():
        print("Press 'q' to quit, 's' to save frame")
    else:
        print("No DISPLAY detected - running in headless mode (no window).")
    if args.save_video:
        print(f"Annotated video will be saved to: {args.out}")
    print("====================================")

    detector = TRTDetector(args.engine, args.conf, args.iou)

    if args.source == "0":
        cap = cv2.VideoCapture(0)
    else:
        cap = cv2.VideoCapture(args.source)

    if not cap.isOpened():
        print(f"[ERR] Cannot open source: {args.source}")
        sys.exit(1)

    # Prepare video writer if requested
    writer = None
    if args.save_video:
        # Try to get FPS from source; fallback to 10 if unknown
        src_fps = cap.get(cv2.CAP_PROP_FPS)
        if src_fps is None or src_fps <= 0:
            src_fps = 10.0
        ret, test_frame = cap.read()
        if not ret or test_frame is None:
            print("[ERR] Could not read first frame to initialize VideoWriter.")
            cap.release()
            sys.exit(1)
        height, width = test_frame.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.out, fourcc, src_fps, (width, height))
        if not writer.isOpened():
            print(f"[ERR] Could not open VideoWriter for {args.out}")
            writer = None
        # Rewind by reinjecting first frame into loop
        first_frame = test_frame
    else:
        first_frame = None

    win = "TRT Inference"
    show_window = has_display()
    if show_window:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    frame_count = 0
    t0 = time.time()

    # Main loop
    while True:
        if first_frame is not None:
            frame = first_frame
            first_frame = None
            ret = True
        else:
            ret, frame = cap.read()
        if not ret or frame is None:
            print("[INFO] End of stream or cannot read frame.")
            break

        frame_count += 1
        try:
            dets = detector.infer_frame(frame)
            vis = detector.draw(frame, dets)
            # Debug: show how many detections we have for early frames
            if frame_count <= 5 or frame_count % 30 == 0:
                print(f"[INFO] Frame {frame_count}: {len(dets)} detections")
        except Exception as e:
            print(f"[ERR] Inference error: {e}")
            vis = frame

        # Write annotated frame to video file if enabled
        if writer is not None:
            writer.write(vis)

        if show_window:
            cv2.imshow(win, vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                fname = f"trt_frame_{int(time.time())}.jpg"
                cv2.imwrite(fname, vis)
                print(f"[INFO] Saved {fname}")

        if frame_count % 60 == 0:
            dt = time.time() - t0
            fps = frame_count / dt if dt > 0 else 0
            print(f"[INFO] Frames: {frame_count}, FPS: {fps:.2f}")

    cap.release()
    if writer is not None:
        writer.release()
    if show_window:
        cv2.destroyAllWindows()
    print("[INFO] Done.")


if __name__ == "__main__":
    run()