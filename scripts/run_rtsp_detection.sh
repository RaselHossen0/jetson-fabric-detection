#!/bin/bash
# Quick script to run fabric defect detection on Seeed Studio camera RTSP stream

# Get script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODES_DIR="$(dirname "$SCRIPT_DIR")"

RTSP_URL="rtsp://admin:admin@192.168.42.1:554/live"
ENGINE_FILE="${1:-models/model.engine}"
CONF_THRESHOLD="${2:-0.5}"

echo "=========================================="
echo "Fabric Defect Detection - RTSP Stream"
echo "=========================================="
echo "RTSP URL: $RTSP_URL"
echo "Model: $ENGINE_FILE"
echo "Confidence: $CONF_THRESHOLD"
echo "=========================================="

# Check if engine file exists (try relative to codes directory)
if [ ! -f "$ENGINE_FILE" ] && [ ! -f "$CODES_DIR/$ENGINE_FILE" ]; then
    echo "Error: Engine file not found: $ENGINE_FILE"
    echo "Usage: $0 [models/model.engine] [confidence]"
    exit 1
fi

# Use absolute path if relative path doesn't exist
if [ ! -f "$ENGINE_FILE" ]; then
    ENGINE_FILE="$CODES_DIR/$ENGINE_FILE"
fi

cd "$CODES_DIR"
python3 inference/rtsp_inference.py --rtsp "$RTSP_URL" --engine "$ENGINE_FILE" --conf "$CONF_THRESHOLD"

