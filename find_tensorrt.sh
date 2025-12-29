#!/bin/bash
# Find TensorRT installation on Jetson

echo "============================================================"
echo "Finding TensorRT Installation"
echo "============================================================"

echo ""
echo "1. Checking for TensorRT Python packages:"
find /usr -name "tensorrt" -type d 2>/dev/null | head -10

echo ""
echo "2. Checking common Python dist-packages:"
for pyver in 3.6 3.8 3.9; do
    path="/usr/lib/python${pyver}/dist-packages"
    if [ -d "$path" ]; then
        echo "  $path: EXISTS"
        if [ -d "$path/tensorrt" ]; then
            echo "    ✅ TensorRT found here!"
        fi
    else
        echo "  $path: NOT FOUND"
    fi
done

echo ""
echo "3. Testing system Python versions:"
for py in /usr/bin/python3 /usr/bin/python3.6 /usr/bin/python3.8; do
    if [ -f "$py" ]; then
        echo -n "  $py: "
        $py --version 2>&1
        echo -n "    TensorRT: "
        $py -c "import tensorrt; print('✅ Available -', tensorrt.__version__)" 2>&1 || echo "❌ Not available"
    fi
done

echo ""
echo "============================================================"
echo "Recommended: Use system Python instead of pyenv"
echo "============================================================"
echo ""
echo "Try running with system Python:"
echo "  /usr/bin/python3 inference/rtsp_inference.py ..."
echo ""
echo "Or set PYTHONPATH (adjust version as needed):"
echo "  export PYTHONPATH=/usr/lib/python3.6/dist-packages:\$PYTHONPATH"
echo "  export PYTHONPATH=/usr/lib/python3.8/dist-packages:\$PYTHONPATH"

