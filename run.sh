#!/bin/bash
# macOS Apple Silicon: set OMP/ObjC env vars before the process starts
# so they are in place before any C-extension (torch/cv2/numpy) is imported.
export KMP_DUPLICATE_LIB_OK=TRUE
export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES

source .venv/bin/activate
# Use server.py instead of invoking uvicorn directly — server.py also sets
# the env vars via os.environ (belt-and-suspenders) and disables ultralytics
# background threads before the app is loaded.
python server.py
