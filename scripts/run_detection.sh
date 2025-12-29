#!/bin/bash
# Script to run fabric defect detection on Jetson
# Easy to run from GUI or terminal - no input required

# Get script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODES_DIR="$(dirname "$SCRIPT_DIR")"

cd "$CODES_DIR" || exit 1

# Set DISPLAY if not set (for GUI access)
if [ -z "$DISPLAY" ]; then
    # Try to find the display (usually :0 for local display)
    if [ -e /tmp/.X11-unix/X0 ]; then
        export DISPLAY=:0
    elif [ -e /tmp/.X11-unix/X1 ]; then
        export DISPLAY=:1
    else
        # Try common display values
        export DISPLAY=:0.0
    fi
fi

echo "=========================================="
echo "Fabric Defect Detection"
echo "=========================================="
echo "Starting detection with:"
echo "  Engine: models/model.engine"
echo "  Confidence: 0.6"
echo "  Display: Enabled (DISPLAY=$DISPLAY)"
echo "  Save detections: Yes"
echo "  Output folder: my_detections"
echo "=========================================="
echo ""

# Run with error handling
python3 utils/run_camera_detection.py \
    --engine models/model.engine \
    --conf 0.6 \
    --display \
    --save \
    --output my_detections

EXIT_CODE=$?

if [ $EXIT_CODE -ne 0 ]; then
    echo ""
    echo "⚠️  Script exited with error code: $EXIT_CODE"
    echo "If display error occurred, try running without --display:"
    echo "  python3 utils/run_camera_detection.py --engine models/model.engine --conf 0.6 --save --output my_detections"
fi

echo ""
echo "=========================================="
echo "Detection completed!"
echo "=========================================="

