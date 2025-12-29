# 🧵 Fabric Defect Detection System

A high-performance real-time fabric defect detection system using **YOLOv8** and **TensorRT** optimized for **NVIDIA Jetson Nano**. This system can detect various fabric defects in real-time from camera streams, video files, or batch image processing.

![Jetson Nano](https://img.shields.io/badge/Platform-Jetson%20Nano-green)

![Python](https://img.shields.io/badge/Python-3.6-blue)

![TensorRT](https://img.shields.io/badge/TensorRT-Optimized-orange)

![YOLOv8](https://img.shields.io/badge/YOLOv8-Detection-red)

## 📋 Table of Contents

- [Features](#-features)
- [Detected Defects](#-detected-defects)
- [Installation](#-installation)
- [Quick Start](#-quick-start)
- [Usage Examples](#-usage-examples)
- [Performance Optimization](#-performance-optimization)
- [Project Structure](#-project-structure)
- [Troubleshooting](#-troubleshooting)
- [Contributing](#-contributing)
- [License](#-license)

## ✨ Features

- 🚀 **Real-time Detection**: Process RTSP streams, USB cameras, and video files
- ⚡ **High Performance**: Optimized with TensorRT for maximum FPS (10-40+ FPS)
- 🎯 **Multiple Inference Modes**: Fast mode (no drawing), standard mode (with visualization)
- 📊 **Batch Processing**: Process multiple images/videos efficiently
- 🌐 **Web Interface**: Upload and process videos via web UI
- 🔧 **Flexible Input**: Support for RTSP, USB cameras, HTTP MJPEG, and video files
- 💾 **Post-processing**: Save raw detections for later annotation
- 📈 **Performance Monitoring**: Real-time FPS and inference time tracking

## 🎯 Detected Defects

The system can detect the following fabric defect classes:

1.**Fly Yarn** - Loose or protruding yarn threads

2.**Needle Broken** - Broken needle marks

3.**Set off** - Fabric misalignment

4.**Hole** - Holes or tears in fabric

5.**Objects** - Foreign objects on fabric

6.**Oil Spot** - Oil stains or spots

7.**Thread Error** - Threading defects

## 📦 Installation

### Prerequisites

- NVIDIA Jetson Nano with JetPack 4.6+ or JetPack 5.x
- Python 3.6 (system Python on Jetson)
- TensorRT (pre-installed on Jetson)
- OpenCV 4.x (pre-installed on Jetson)
- CUDA (pre-installed on Jetson)

### Dependencies

```bash
# Install Python dependencies
pip3 install numpy opencv-python pycuda

# For web interface (optional)
pip3 install flask

# For video processing (if needed)
pip3 install moviepy
```

### Model Setup

1. Place your TensorRT engine file in the `models/` directory:

   ```
   models/
   ├── model.engine          # Your TensorRT engine file
   └── best_model_*.engine   # Alternative model files
   ```


2. Convert your YOLOv8 model to TensorRT:

   ```bash
   # Example conversion (adjust paths as needed)
   trtexec --onnx=model.onnx --saveEngine=models/model.engine --fp16
   ```

## 🚀 Quick Start

### Single Image Detection

```bash
/usr/bin/python3.6 inference/trt_single_image.py \
    --image test.jpg \
    --engine models/model.engine \
    --output result.jpg
```

### Real-time RTSP Stream

```bash
/usr/bin/python3.6 inference/rtsp_inference.py \
    --rtsp "rtsp://admin:password@192.168.1.100:554/stream" \
    --engine models/model.engine \
    --save \
    --output output
```

### Fast Camera Inference (Maximum FPS)

```bash
/usr/bin/python3.6 inference/camera_inference_fast.py \
    --camera 0 \
    --engine models/model.engine \
    --skip 2 \
    --output detections_fast
```

## 📖 Usage Examples

### 1. RTSP Stream Inference

**Standard Mode (with real-time visualization):**

```bash
/usr/bin/python3.6 inference/rtsp_inference.py \
    --rtsp "rtsp://admin:Admin321@192.168.1.108:554/cam/realmonitor?channel=1&subtype=1" \
    --engine models/model.engine \
    --conf 0.3 \
    --save \
    --output output
```

**Fast Mode (no drawing, saves JSON for post-processing):**

```bash
/usr/bin/python3.6 inference/rtsp_inference_fast.py \
    --rtsp rtsp://admin:admin@192.168.42.1:554/live \
    --engine models/model.engine \
    --output detections_raw \
    --no-save-frames  # Skip saving frames for maximum speed
```

**Post-process saved detections:**

```bash
/usr/bin/python3.6 inference/postprocess_detections.py \
    --input detections_raw \
    --output detections_annotated
```

### 2. USB Camera Inference

```bash
# Standard camera (index 0)
/usr/bin/python3.6 inference/camera_inference_fast.py \
    --camera 0 \
    --engine models/model.engine

# With frame skipping (process every 3rd frame)
/usr/bin/python3.6 inference/camera_inference_fast.py \
    --camera 0 \
    --engine models/model.engine \
    --skip 3 \
    --buffer 20
```

### 3. Video File Processing

**Command-line:**

```bash
/usr/bin/python3.6 inference/video_inference.py \
    --video input_video.mp4 \
    --engine models/model.engine \
    --output output_video.mp4 \
    --export-json  # Export detections to JSON
```

**Web Interface:**

```bash
# Start web server
/usr/bin/python3.6 inference/video_upload_server.py \
    --host 0.0.0.0 \
    --port 5000

# Open browser: http://jetson-ip:5000
# Upload video through web interface
```

### 4. Batch Image Processing

```bash
/usr/bin/python3.6 inference/batch_inference.py \
    --input images/ \
    --engine models/model.engine \
    --output results/ \
    --conf 0.3
```

### 5. Multi-Camera Support

```bash
# Auto-detect camera type (MJPEG, RTSP, USB)
/usr/bin/python3.6 inference/camera_inference_multi.py \
    --camera http://192.168.42.1/mjpeg \
    --engine models/model.engine
```

## ⚡ Performance Optimization

### Expected Performance

| Mode | FPS | Use Case |

|------|-----|----------|

| Standard (with drawing) | 10-15 | Real-time visualization |

| Fast (no drawing) | 15-20 | Maximum throughput |

| Fast + Frame skipping | 25-40+ | High-speed inspection |

### Optimization Tips

1.**Use Fast Mode**: Skip drawing operations for maximum FPS

```bash

--no-save-frames  # Don't save frames

--skip 2          # Process every 2nd frame

```

2.**Maximize Power Mode** (Jetson):

```bash

sudo nvpmodel -m 0      # Max performance mode

sudo jetson_clocks       # Max all clocks

```

3.**Frame Skipping**: Process every Nth frame

```bash

--skip 3  # Process every 3rd frame

```

4.**Buffer Management**: Adjust buffer size for high FPS cameras

```bash

--buffer 20  # Larger buffer for high FPS

```

5.**Lower Resolution**: Use 320x320 or 416x416 for faster inference

- Re-export model with lower input resolution
- Trade-off: May miss smaller defects

### Advanced Optimizations

-**INT8 Quantization**: 2-3x speedup (requires calibration dataset)

-**Model Pruning**: Use YOLOv8n (nano) for faster inference

-**Temporal Filtering**: Skip static frames (motion detection)

-**Dynamic Batching**: Process multiple frames together

## 📁 Project Structure

```

codes/

├── inference_engine.py          # Core TensorRT inference engine

├── models/                       # TensorRT engine files

│   ├── model.engine

│   └── best_model_*.engine

├── inference/                    # Inference scripts

│   ├── rtsp_inference.py         # RTSP stream (with drawing)

│   ├── rtsp_inference_fast.py    # RTSP stream (fast, no drawing)

│   ├── camera_inference_fast.py  # USB camera (fast, multi-threaded)

│   ├── camera_inference_multi.py # Multi-camera support

│   ├── video_inference.py        # Video file processing

│   ├── video_upload_server.py    # Web interface for video upload

│   ├── batch_inference.py        # Batch image processing

│   ├── postprocess_detections.py # Post-process JSON results

│   └── trt_single_image.py       # Single image inference

├── utils/                        # Utility scripts

│   ├── check_rtsp_stream.py      # Test RTSP connectivity

│   ├── find_camera_ip.py         # Find camera IP

│   └── find_camera_endpoints.py  # Discover camera endpoints

├── scripts/                      # Shell scripts

│   ├── run_detection.sh

│   └── run_rtsp_detection.sh

└── output/                       # Output directory

```

## 🔧 Troubleshooting

### TensorRT Import Error

**Problem**: `ModuleNotFoundError: No module named 'tensorrt'`

**Solution**: Use system Python 3.6:

```bash
/usr/bin/python3.6 <script_name>  # Not python3 or python
```

### RTSP Connection Issues

**Problem**: Cannot connect to RTSP stream

**Solution**:

1. Test stream connectivity:

   ```bash
   /usr/bin/python3.6 utils/check_rtsp_stream.py --rtsp <your_rtsp_url>
   ```


2. Try different RTSP options:

   ```bash

# Add timeout and TCP transport

rtsp://user:pass@ip:port/stream?rtsp_transport=tcp&timeout=5000000

```

3. Check camera IP:

   ```bash
   /usr/bin/python3.6 utils/find_camera_ip.py
   ```


### Low FPS Performance


**Solutions**:

1. Enable max power mode: `sudo nvpmodel -m 0 && sudo jetson_clocks`

2. Use fast mode (no drawing): `rtsp_inference_fast.py`

3. Enable frame skipping: `--skip 2`

4. Reduce input resolution (re-export model)


### CUDA Context Errors


**Problem**: `pycuda._driver.LogicError: context::pop failed`


**Solution**: The script handles this automatically. If issues persist, ensure you're using the latest version of the inference scripts.


### GStreamer Warnings


**Problem**: H.264 decode warnings


**Solution**: These are non-fatal warnings. The script suppresses them automatically. If stream works, you can ignore them.


## 🎓 Research & Optimization Methods


This project implements several research-backed optimization techniques:


1.**TensorRT Optimization**: 101-680% performance improvement over baseline GPU inference

2.**Hardware-Accelerated Decoding**: GStreamer hardware decoder for RTSP streams

3.**Frame Skipping**: Temporal sampling for high-speed inspection

4. **Post-processing Separation**: Decouple inference from visualization for maximum throughput

5. **Hardware-Accelerated Video Decoding**: Uses Jetson's hardware decoder (omxh264dec) for RTSP streams

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- NVIDIA for Jetson platform and TensorRT
- Ultralytics for YOLOv8
- OpenCV community
- All contributors and researchers in the field

## 📧 Contact

For questions, issues, or contributions, please open an issue on GitHub.

---

**Made with ❤️ for real-time fabric defect detection**
