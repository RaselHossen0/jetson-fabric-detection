#!/usr/bin/env python3
"""
Check TensorRT installation on Jetson
"""

import sys
import os
import subprocess

print("=" * 60)
print("TensorRT Installation Check")
print("=" * 60)

# Check Python version
print(f"\nPython version: {sys.version}")
print(f"Python executable: {sys.executable}")

# Check if using pyenv
is_pyenv = '.pyenv' in sys.executable
if is_pyenv:
    print("⚠️  WARNING: Using pyenv Python - TensorRT may not be available!")
    print("   TensorRT is typically installed for system Python")
    print("   Try using: /usr/bin/python3 (system Python)")

# Check system Python
print("\n" + "=" * 60)
print("Checking System Python...")
print("=" * 60)
system_python_paths = [
    "/usr/bin/python3",
    "/usr/bin/python3.6",
    "/usr/bin/python3.8",
    "/usr/bin/python3.9",
]

for py_path in system_python_paths:
    if os.path.exists(py_path):
        try:
            result = subprocess.run([py_path, "--version"], 
                                  capture_output=True, text=True, timeout=2)
            print(f"  {py_path}: {result.stdout.strip()}")
        except:
            print(f"  {py_path}: EXISTS (but can't run)")

# Check common TensorRT locations
tensorrt_paths = [
    "/usr/lib/python3.6/dist-packages",
    "/usr/lib/python3.8/dist-packages",
    "/usr/lib/python3.9/dist-packages",
    "/usr/lib/python3.10/dist-packages",
    "/usr/local/lib/python3.6/dist-packages",
    "/usr/local/lib/python3.8/dist-packages",
    "/usr/local/lib/python3.9/dist-packages",
    "/usr/local/lib/python3.10/dist-packages",
    "/usr/lib/aarch64-linux-gnu",
]

print("\n" + "=" * 60)
print("Checking TensorRT paths:")
print("=" * 60)
tensorrt_found = False
for path in tensorrt_paths:
    exists = os.path.exists(path)
    tensorrt_in_path = os.path.exists(os.path.join(path, "tensorrt"))
    if exists:
        print(f"  {path}: EXISTS")
        if tensorrt_in_path:
            print(f"    ✅ TensorRT FOUND HERE!")
            tensorrt_found = True
            # Try to import from this path
            if path not in sys.path:
                sys.path.insert(0, path)
                try:
                    import tensorrt as trt
                    print(f"    ✅ Can import TensorRT from here! Version: {trt.__version__}")
                except:
                    print(f"    ⚠️  TensorRT directory exists but can't import")
    else:
        print(f"  {path}: NOT FOUND")

# Try to import
print("\n" + "=" * 60)
print("Attempting to import TensorRT...")
print("=" * 60)

try:
    import tensorrt as trt
    print("✅ TensorRT imported successfully!")
    print(f"   Version: {trt.__version__}")
    print(f"   Location: {trt.__file__}")
except ImportError as e:
    print(f"❌ Failed to import TensorRT: {e}")
    print("\n" + "=" * 60)
    print("SOLUTIONS:")
    print("=" * 60)
    if is_pyenv:
        print("\n1. USE SYSTEM PYTHON (Recommended):")
        print("   /usr/bin/python3 check_tensorrt.py")
        print("   or")
        print("   /usr/bin/python3.6 check_tensorrt.py")
        print("\n2. Add TensorRT path to PYTHONPATH:")
        if tensorrt_found:
            print("   export PYTHONPATH=/usr/lib/python3.6/dist-packages:$PYTHONPATH")
            print("   or")
            print("   export PYTHONPATH=/usr/lib/python3.8/dist-packages:$PYTHONPATH")
        else:
            print("   First find TensorRT location:")
            print("   find /usr -name 'tensorrt' -type d 2>/dev/null")
    else:
        print("\n1. Add TensorRT to Python path:")
        print("   export PYTHONPATH=/usr/lib/python3.6/dist-packages:$PYTHONPATH")
        print("   or")
        print("   export PYTHONPATH=/usr/lib/python3.8/dist-packages:$PYTHONPATH")
        print("\n2. Check if TensorRT is installed:")
        print("   dpkg -l | grep tensorrt")
        print("   find /usr -name 'tensorrt' -type d 2>/dev/null")

# Check PyCUDA
print("\n" + "=" * 60)
print("Checking PyCUDA...")
print("=" * 60)

try:
    import pycuda.driver as cuda
    import pycuda.autoinit
    print("✅ PyCUDA imported successfully!")
    print(f"   CUDA version: {cuda.get_version()}")
except ImportError as e:
    print(f"❌ Failed to import PyCUDA: {e}")
    print("\nInstall PyCUDA:")
    print("   pip3 install pycuda")

print("\n" + "=" * 60)

