#!/bin/bash
# Wrapper script to run fast RTSP inference and suppress PyCUDA cleanup errors

python3.6 inference/rtsp_inference_fast.py "$@" 2>&1 | grep -v "Error in atexit._run_exitfuncs" | grep -v "AttributeError: 'NoneType' object has no attribute 'pop'" | grep -v "context.pop()"


